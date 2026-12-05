"""Full, eager TinyLlama inference from a local Hugging Face model directory."""
import argparse
import time
from pathlib import Path

import torch
import transformers


class GraphRunner:
    """Capture prefill and either a reusable decode or one graph per fixed position."""
    def __init__(self, model, prompt, steps, fixed_positions=False, reuse_io=False):
        self.model = model
        self.fixed_positions = fixed_positions
        length = prompt.shape[1]
        self.cache = transformers.StaticCache(config=model.config, max_batch_size=1,
            max_cache_len=length + steps, device=prompt.device, dtype=model.dtype)
        self.prefill_ids = prompt.clone()
        self.token = prompt[:, :1].clone()
        self.position = torch.tensor([length], device=prompt.device)
        self.positions = torch.arange(length, device=prompt.device)
        self.keys = torch.arange(length + steps, device=prompt.device)

        def attention_mask(positions):
            return (self.keys[None, :] <= positions[:, None])[None, None, :, :]

        def evaluate(ids, positions, mask):
            if mask is None:
                mask = attention_mask(positions)
            return model(input_ids=ids, past_key_values=self.cache, cache_position=positions,
                         attention_mask=mask, use_cache=True, logits_to_keep=1).logits[0, -1].float()

        self.graphs, self.outputs = [], []
        self.capture_positions = [self.positions, self.position]
        if fixed_positions:
            self.capture_positions += [self.position + i for i in range(1, steps)]
        if fixed_positions or reuse_io:
            self.host_prompt = prompt.cpu().pin_memory()
            self.host_token = torch.empty((1,1), dtype=prompt.dtype, pin_memory=True)
            self.host_outputs = torch.empty((steps+1,model.config.vocab_size), dtype=torch.float32, pin_memory=True)
        self.capture_masks = [attention_mask(p) if fixed_positions else None for p in self.capture_positions]
        for i, (pos, mask) in enumerate(zip(self.capture_positions, self.capture_masks)):
            ids = self.token if i else self.prefill_ids
            # Warm lazy kernel selection and allocate cache storage before capture.
            evaluate(ids, pos, mask)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = evaluate(ids, pos, mask)
            self.graphs.append(graph)
            self.outputs.append(out)

    def evaluate(self, x, index):
        if index:
            self.token.copy_(x)
            self.position.fill_(self.prefill_ids.shape[1] + index - 1)
        else:
            self.prefill_ids.copy_(x)
        which = int(index > 0)
        self.graphs[which].replay()
        return self.outputs[which].cpu()

    def evaluate_host(self, previous, index):
        if index:
            self.host_token[0,0] = previous
            self.token.copy_(self.host_token, non_blocking=True)
            if not self.fixed_positions:
                self.position.fill_(self.prefill_ids.shape[1] + index - 1)
        else:
            self.prefill_ids.copy_(self.host_prompt, non_blocking=True)
        which = index if self.fixed_positions else int(index > 0)
        self.graphs[which].replay()
        host = self.host_outputs[index]
        host.copy_(self.outputs[which])
        return host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16",
                        help="arithmetic for the control; the checkpoint stores BF16 values")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--position-graphs", action="store_true",
                        help="capture each decode position and reuse pinned host I/O")
    parser.add_argument("--reuse-io", action="store_true", help="reuse pinned host I/O with shared decode graph")
    parser.add_argument("--logits", type=Path)
    args = parser.parse_args()
    prompt = list(map(int, args.prompt.read_text().split()))
    if args.reps < 1 or args.steps < 1 or args.warmups < 0 or not prompt:
        parser.error("invalid run dimensions")
    pinned_io = args.position_graphs or args.reuse_io
    if (args.graph or pinned_io) and args.device != "cuda":
        parser.error("CUDA graphs require CUDA")
    free_before = torch.cuda.mem_get_info()[0] if args.device == "cuda" else 0
    start = time.perf_counter()
    model = transformers.LlamaForCausalLM.from_pretrained(
        args.model, torch_dtype=getattr(torch, args.dtype), attn_implementation="sdpa",
        local_files_only=True).to(args.device).eval()
    tokens = torch.tensor([prompt], device=args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    with torch.inference_mode():
        runner = (GraphRunner(model, tokens, args.steps, args.position_graphs, args.reuse_io)
                  if args.graph or pinned_io else None)
    print(f"setup_ms {(time.perf_counter() - start) * 1000:.3f}")
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"resident_parameter_bytes {parameter_bytes} streaming_weight_workspace_bytes 0")
    if args.device == "cuda":
        print(f"device_setup_delta_bytes {free_before - torch.cuda.mem_get_info()[0]}")
    print(f"torch {torch.__version__} transformers {transformers.__version__} dtype {model.dtype}")
    first = None
    with torch.inference_mode():
        for rep in range(-args.warmups, args.reps):
            ids, outputs = [], []
            started = time.perf_counter()
            cache = None if runner else transformers.DynamicCache()
            x = tokens
            for i in range(args.steps + 1):
                if pinned_io:
                    host = runner.evaluate_host(ids[-1] if i else None, i)
                elif runner:
                    host = runner.evaluate(x, i)
                else:
                    result = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    cache = result.past_key_values
                    host = result.logits[0, -1].float().cpu()
                # Both runners return a full vocabulary vector before greedy selection.
                token = host.argmax().item()
                ids.append(token)
                outputs.append(host)
                if i == 0:
                    ready = time.perf_counter()
                if i < args.steps and not pinned_io:
                    x = torch.tensor([[token]], device=args.device)
            done = time.perf_counter()
            if rep >= 0:
                print(f"sample {rep+1} prefill_ms {(ready-started)*1000:.6f} "
                      f"decode_ms {(done-ready)*1000:.6f} steps {args.steps}")
            logits = torch.stack(outputs)
            if first is None:
                first = logits
            elif not torch.equal(first, logits):
                raise ValueError("repeated run changed logits")
    print("tokens", *ids)
    if args.logits:
        logits.numpy().astype("<f4", copy=False).tofile(args.logits)


if __name__ == "__main__":
    main()
