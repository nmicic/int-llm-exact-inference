# From Euler’s identity to an integer-only transformer

By Nenad Mićić, Belgium · [ORCID](https://orcid.org/0009-0005-6816-8621) · [https://github.com/nmicic/int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) · [DOI (all versions)](https://doi.org/10.5281/zenodo.25017343)

**Could I check Euler’s identity using only integers?** That question led me to write [`fp_math.h`](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/fp_math.h), the math library behind [int-llm](https://github.com/nmicic/int-llm).

Once I could approximate π, sine and cosine that way, I had a second question. Could I run a whole transformer using only integers, from reading “The capital of France is” to choosing “Paris” as the next word?

I tried it with TinyLlama, a language model that uses a transformer to predict what comes next in a piece of text. The same function I used to compute sine and cosine for Euler’s identity helps TinyLlama tell where each word occurs.

The next challenge was speed. My GPU can multiply eight-bit integers very quickly. What could I do when my numbers needed more than eight bits? I borrowed a calculation from my search for Cunningham chains of prime numbers. You can [try the eight-bit calculation](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=0&zoom=0) as we go.

## How can an integer represent a fraction?

Suppose we agree that 100 means one. I store 314. You read 314 as 3.14. To take half, the computer divides 314 by 2 and gets 157. I put the decimal point back when I show you **1.57**.

This is **fixed-point arithmetic**. At a scale of 100 I can store 3.14 or 3.15. Half of 3.15 is 1.575, so I have to choose how to round it to 1.57 or 1.58. I also have to leave room for the largest number I expect to store.

In `fp_math.h` I use a much larger scale. The integer **281,474,976,710,656**, or 2⁴⁸, means one. The name **Q16.48** tells me how I use the 64 bits. I keep 48 for the fractional part and 16 for the whole part, including the sign. [10]

## Euler’s identity as a half turn

Start at (1, 0) on a circle of radius one. Turn halfway around the circle, an angle of π radians. You arrive at (−1, 0). Add one to the horizontal coordinate and you land at (0, 0). That is the geometry behind [Euler’s identity](https://nmicic.github.io/int-llm/viz/math/euler-complete-journey.html).

$$
e^{i\pi}+1=0.
$$

The [math gallery](https://nmicic.github.io/int-llm/viz/) shows the turn. Now we can check how close the integer calculation gets to zero.

## What the C code actually computes

After a turn through an angle θ, cosine gives the horizontal coordinate and sine gives the vertical one. Euler’s formula writes those two coordinates as one complex number. The *i* marks the vertical part. At θ = π we expect a cosine of −1 and a sine of 0.

$$
e^{i\theta}=\cos\theta+i\sin\theta.
$$

I call `fp_sincos(FP_PI, ...)` to get both coordinates. The function makes a series of smaller turns using integer shifts, additions and subtractions. This method is called CORDIC. The library also uses integer multiplication, division and square root to prepare the constants it needs. [10][11]

I ran the C program in the appendix twice. One version uses the compiler’s 128-bit integers. The other does the same work with pairs of 64-bit integers. Both returned these values.

| Quantity | Stored integer |
|---|---:|
| One | 281,474,976,710,656 |
| Computed π | 884,279,719,003,552 |
| Cosine at the computed π | −281,474,976,710,667 |
| Sine at the computed π | 0 |
| Real component after adding one | −11 |
| Cosine at zero angle | 281,474,976,710,667 |
| Sine at zero angle | 0 |

Add the stored one to the stored cosine. The large numbers almost cancel, leaving **−11**. That is eleven steps below zero on our scale. Divide by 2⁴⁸ to see the size of the error.

$$
(-11\cdot2^{-48},\,0)\approx(-3.908\times10^{-14},\,0).
$$

### Where did those eleven steps come from?

Look at the cosine at zero in the table. It is eleven steps above one. For a half turn, the code subtracts the stored angle from the stored π and flips the sign of the cosine. Here π − π gives exactly zero. The same eleven steps now appear with the opposite sign. [10]

I can use this result to catch a change in the rotation code. To check the accuracy of π itself, I need a different test because the two copies of π cancel. The appendix shows that comparison.

The Euler animation uses JavaScript floating-point numbers to draw the geometry. The figures in the table come from the integer C program. [12]

## How the same rotation helps TinyLlama read a sentence

Take the prompt **“The capital of France is”**. A tokenizer splits text into pieces called *tokens* and assigns each an integer ID. In this example each word is one token. The original `int-llm` test uses these [six IDs](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/llama_int.c#L3045-L3049), including a start marker.

| Token | Start | The | capital | of | France | is |
|---|---:|---:|---:|---:|---:|---:|
| ID | 1 | 450 | 7483 | 310 | 3444 | 338 |

Each ID selects a row of 2,048 numbers learned during training. TinyLlama updates those numbers through 22 layers. The calculations inside each layer use the same fixed-point arithmetic as the Euler example. [23][24]

**Prepare the numbers.** The layer first adjusts the size of the 2,048 numbers. It squares them, averages the squares and adds a small constant to avoid division by zero. The library computes the reciprocal of the square root using integers. The layer multiplies each number by this factor and by a learned weight. This step is called *normalization*.

**Multiply and add.** Take a row of weights, multiply each weight by the matching input and add the products. This is a *dot product*. Repeating it with different rows builds three lists of numbers for each token, called the *query*, *key* and *value*.

**Include word order.** The model compares the query at “is” with the keys at “France”, “capital” and the other positions. Before the comparison, it rotates pairs of numbers in the queries and keys. The angle depends on the position and the pair.

The [rotation code](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/llama_int.c#L970-L1007) calls **`fp_sincos`** to build a table of sines and cosines. For “The” at position 1, the first pair turns by one radian. For the test point (1, 0), I get the integers `152081578960945` and `236853025851497`. Divide each by 2⁴⁸ and you see approximately **(0.5403, 0.8415)**. The layer uses the stored integers directly. This way of encoding position is called *rotary position embedding* (RoPE).

**Combine information from the tokens.** Each comparison is a dot product that gives a score. A function called *softmax* turns these scores into weights using an integer approximation of the exponential and a division. The higher the score, the more that position’s values contribute to the weighted sum. This is *attention*. The layer then updates the numbers again with more weighted sums and a function called SiLU, which also uses the exponential. [23]

**Choose the next token.** After the last layer, the model produces 32,000 scores, one per possible token. In greedy decoding it picks the highest score. Comparing integers is enough because all the scores use the same scale.

In the [recorded Raspberry Pi 5 run](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/validation/cpu/PI_5_MODEL_B_16GB/results/2026-07-30-pi5-tinyllama.txt#L25-L32), the winning ID was **3681**. The [tokenizer](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/5243d158d6f4b356f1142ea8fd6a99cb5ac2c0e1/tokenizer.json) turns it into a space followed by **Paris**. The program fed 3681 back into the model and got **29889**, a period.

That run used the original Q16.48 model in `int-llm`. Could eight-bit multipliers speed up those dot products? I already had a useful piece of code from a prime search.

## Why Cunningham chains line up

In a Cunningham chain of the first kind, each prime is twice the previous one plus one. Start with **89**. Double it and add one to get **179**. Repeat to get **359**. In symbols,

$$
p_{j+1}=2p_j+1.
$$

Add one to each prime. Now we have **90, 180 and 360**. Each number is exactly twice the one before it.

$$
p_{j+1}+1=2(p_j+1).
$$

Remove all factors of two and each leaves 45. I first saw the pattern in my [Cunningham chain search](https://nmicic.github.io/cunningham-chain-search/visualizations/). Follow the three primes in [p+1 Analysis](https://nmicic.github.io/cunningham-chain-search/visualizations/p1-analysis/) and [3D Fold](https://nmicic.github.io/cunningham-chain-search/visualizations/3d-fold/).

### From doubling to a position on the grid

Each side of the square grid has *D* cells. Both tools double a number until it reaches the bottom layer, which starts at *D*². They subtract *D*² to get an index and divide it by *D*. The remainder gives the column and the whole part of the quotient gives the row.

$$
X=\text{index}\bmod D,\qquad
Z=\lfloor\text{index}/D\rfloor.
$$

The 3D view shows height. The p+1 view looks down from above and keeps the top number in each column. Set *D* to 16. [13][14]

| Prime p | p + 1 | Position of p: (X, Z) | Position of p + 1: (X, Z) |
|---:|---:|---|---|
| 89 | 90 | (4, 6) | (8, 6) |
| 179 | 180 | (6, 6) | (8, 6) |
| 359 | 360 | (7, 6) | (8, 6) |

The primes sit in a row. The shifted values all reach 360. Subtract 256 to get index 104. Divide by 16 to get 6 with remainder 8. That explains the shared position (8, 6).

### Where the remainders enter

The display lights up 3 and 5 because both divide 90, 180 and 360. Each original prime therefore leaves remainder 2 when divided by 3 and remainder 4 when divided by 5. In both cases the prime is one short of a multiple of the divisor. For divisor *q*, we write

$$
q\mid p+1\quad\Longleftrightarrow\quad p\equiv-1\pmod q.
$$

The **Chinese remainder theorem (CRT)** combines the two clues. Each prime is one short of a multiple of 15, so dividing it by 15 leaves 14.

$$
p\equiv14\pmod{15}.
$$

In my prime search, `crt_combine` merges allowed remainders to find possible starting primes. I reused the same calculation in TinyLlama. This time the missing number was a dot product. [1][18]

## Using small multipliers for a wide result

A signed eight-bit integer, or **INT8**, can hold values from −128 to 127. How can a multiplier with inputs that small help us multiply 1,001 by 700? Pick a divisor and replace each input with a smaller number that has the same remainder. Multiply the replacements. The product still has the right remainder. Repeat with enough divisors and CRT recovers the full answer within a known range.

Researchers have also used small integer multipliers on GPUs to emulate double-precision matrix multiplication. Ootomo, Ozaki and Yokota split numbers into parts. Ozaki Scheme II uses remainders and CRT. Mazumder, Calotoiu and Hoefler studied how to choose the small products. [19–21] Here the model itself uses integers.

## From TinyLlama weights to INT8 inputs

A *checkpoint* stores the weights learned during training. I converted TinyLlama’s original 16-bit floating-point weights (BF16) into two integer formats. [Original TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) · [Two-byte TinyLlama MGWI](https://huggingface.co/nmicic/TinyLlama-1.1B-Chat-v1.0-MGWI)

| Integer checkpoint | Weight values used by its reference |
|---|---|
| Original wide MGW | Signed 64-bit integers at the Q16.48 scale. |
| Two-byte MGWI | Signed 16-bit integers. Attention and feed-forward weights use F12. Token lookup, normalization and final scoring use F11. |

I call the stored integer a *code*. For F12, divide it by 2¹² (4,096) to read the value. For F11, divide by 2¹¹ (2,048).

The converter reads the BF16 bits and computes Q16.48 codes. Very small weights can lose precision here. For the two-byte file it rounds again to the nearest F11 or F12 code, breaking ties away from zero. It rejects codes that exceed the signed 16-bit range. [15][16]

### How the GPU computes a layer’s weighted sums

A *projection* computes one dot product for each row in a table of weights. The numbers fed into the projection are called *activations*. I use a separate calculation, or *channel*, for each divisor. The table of remainders for one divisor is a *residue plane*.

| Step | Representation | What happens |
|---|---|---|
| Load | 16-bit or 64-bit codes | Read the scale for each group of weights. |
| Plan | Largest possible sums | Check for overflow and choose enough divisors. |
| Encode | INT8 inputs | Replace weights and activations with small integers that give the same remainders. |
| Multiply | 32-bit sums | Multiply the pairs and add the products in each channel. |
| Reconstruct | Wider integers | Combine the remainders and recover the signed dot product. |
| Scale | Next activation | Rescale the sum and keep it within the allowed range. |

The GPU can reuse the same divisors for every row of the matrix. [1–4]

### Follow one source weight end to end

Take the example weight **0.25**. All three formats can store it exactly. Its BF16 bit pattern is `0x3e80`.

| Stage | Value or code |
|---|---|
| Source BF16 value | 0.25 |
| Q16.48 code | 0.25 × 2⁴⁸ = 70368744177664 |
| F12 code for an attention weight | 0.25 × 2¹² = 1024 |

Take the F12 code **1024**. Each channel uses a different divisor, called a *modulus*. The remainder is also called a *residue*. Here are the first three.

| Channel | INT8 value | Exact relationship |
|---|---:|---|
| Modulo 256 | 0 | 1024 = 4 × 256 |
| Modulo 255 | 4 | 1024 = 4 × 255 + 4 |
| Modulo 253 | 12 | 1024 = 4 × 253 + 12 |

Zero in the first channel tells us that 1024 is a multiple of 256. The reference weight is still 1024/4096 = 0.25. [Try the one-weight example](https://nmicic.github.io/int-llm-exact-inference/#ex=weight&n=4&zoom=0) to see why the example uses four channels for 0.25 × 1.0.

In a real matrix the runtime can first remove a common power of two from the weights. It restores the factor after recovering the dot product. The multiplication loop never needs to reconstruct each individual weight.

Keeping all these planes in GPU memory can take more space than the original weights. [6]

## A dot product with three terms

Multiply each weight *w* by the matching input *x* and add up the *K* products. The sum is

$$
S=\sum_{j=1}^{K}w_jx_j.
$$

For three pairs of numbers, take

$$
w=[1001,-300,200],\qquad x=[700,401,-502].
$$

Then

$$
S=1001\times700-300\times401+200\times(-502)
=700700-120300-100400
=480000.
$$

All six inputs are outside the INT8 range of −128 to 127. We can still use INT8 multipliers if we keep the running sums in larger integers.

### Representing the inputs as residues

The code tries the largest divisors that fit this scheme first. It selects **256**, **255** and **253** for the first three channels. [1]

Divide 1,001 by 256. The usual remainder is 233, too big for a signed byte. Subtract 256 once to get **−23**. It fits, and 1,001 − (−23) is exactly 4 × 256. For 700 the same trick gives **−68**. The symbol ≡ means the two sides leave the same remainder.

$$
1001\equiv-23\pmod{256},\qquad700\equiv-68\pmod{256}.
$$

When we replace 1,001 by −23, the product changes by a multiple of 256. Replacing 700 by −68 has the same property. Adding the products keeps the remainder intact. Do this for every pair and repeat for each divisor.

| Modulus | Encoded weights | Encoded activations | INT32 sum | Remainder |
|---:|---|---|---:|---:|
| 256 | `[-23, -44, -56]` | `[-68, -111, 10]` | 5,888 | 0 |
| 255 | `[-19, -45, -55]` | `[-65, -109, 8]` | 5,700 | 90 |
| 253 | `[-11, -47, -53]` | `[-59, -105, 4]` | 5,372 | 59 |

The multiplier inputs all fit in eight bits. Keeping the sums in 32 bits gives us the three remainders **0, 90 and 59**.

### Why the first channel returns zero

Take the first row. The three products add up to

$$
(-23)(-68)+(-44)(-111)+(-56)(10)=1564+4884-560=5888.
$$

That sum is exactly 23 × 256, so its remainder is zero. The full answer, 480,000, is also a multiple of 256. The two sums agree modulo 256 even though they have very different magnitudes. [Inspect the first channel](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=1&zoom=1).

### Why these moduli work together

None of the divisors is prime. Look at their factors.

$$
256=2^8,\qquad255=3\times5\times17,\qquad253=11\times23.
$$

No two divisors share a factor larger than one. This is what **pairwise coprime** means. It lets us multiply the three divisors to find how far apart the possible answers are.

## Why overflow still matters

Imagine an eight-bit counter that goes from 255 back to 0. If it reads 4, did you count 4, 260 or 516? This is *overflow*. The counter lost track of the full total. It still gives the right remainder for 256. For 255, though, 260 should leave 5. Using 4 would spoil the answer.

That is why I ask the GPU library, cuBLAS, to multiply **signed 8-bit inputs and add the products in 32 bits**. [2] The largest possible input magnitude is 128. For *K* pairs of inputs *a* and *b*, even if all the products have the same sign, we have

$$
\left|\sum_j a_jb_j\right|\le K\cdot128^2.
$$

With 2,048 pairs, the most we need is 33,554,432. A signed 32-bit integer can hold up to 2,147,483,647. The code checks this limit before starting and rejects rows that could overflow. [3]

## The range check that makes recovery exact

Any two answers with the same three remainders differ by a multiple of

$$
M=256\times255\times253=16515840.
$$

Which one do we want? Of the three inputs in *x*, the largest in absolute value is 700. Suppose every input had that size and all products added in the same direction. This gives an upper limit *B* on the size of the answer.

$$
|S|\le\left(\sum_j|w_j|\right)\max_j|x_j|
=(1001+300+200)\times700
=1050700=B.
$$

So the answer lies between −1,050,700 and +1,050,700. The gap between possible answers is greater than the width of that whole interval.

$$
M=16515840>2B=2101400.
$$

Only one answer can fit. We need the strict inequality because if *M* equals 2*B*, the two endpoints −*B* and *B* give identical remainders. Choosing *M* greater than 2*B* works for every sum in the interval. Some sums can be identified sooner.

For a real matrix, the code has to allow for inputs it has yet to see. It uses the largest sum of absolute weights in any row and the largest possible input magnitude. [3]

## Reconstructing 480,000

Start with the three remainders, **0, 90 and 59**. The first tells us that the answer is a multiple of 256.

$$
S\equiv0\pmod{256}.
$$

Each time we add 256 we increase the remainder on division by 255 by one, until it wraps. To reach the second remainder, 90, take 90 such steps.

$$
r=256\times90=23040.
$$

Consecutive answers matching these first two residues differ by

$$
P=256\times255=65280.
$$

How many steps of 65,280 do we need to get remainder 59 on division by 253? Call the number of steps *t*. We want

$$
23040+65280t\equiv59\pmod{253}.
$$

Divide 23,040 and 65,280 by 253. Their remainders are 17 and 6. Each step adds 6 to the remainder, and we need to add 42.

$$
17+6t\equiv59\pmod{253},\qquad6t\equiv42\pmod{253}.
$$

Here *t* = 7 works, so

$$
r=23040+65280\times7=480000.
$$

How does the implementation find 7? The **modular inverse** of 6 modulo 253 is the integer 211 because

$$
6\times211=1266=1+5\times253.
$$

Multiply the remainder 42 by 211 and reduce modulo 253 to get 7. This step uses integer arithmetic throughout.

The Python code below repeats the same calculation. Start with the answer so far, *r*, and the product of the divisors used so far, *P*. To include remainder *a* for the next divisor *m*, compute

$$
t=((a-r)\,P^{-1})\bmod m,\qquad r\leftarrow r+Pt.
$$

Here *P*⁻¹ is the modular inverse of *P* for divisor *m*. It exists because *P* and *m* have no common factor above one. Multiply *P* by *m* for the next step. The GPU can reuse the same products and inverses across a matrix. [4]

### From the recovered dot product to the next activation

Suppose the inputs use Q16.16, where 65,536 means one. The F12 weights include an extra factor of 4,096. To get back to the input scale, divide the sum by 4,096 and round down. In code this is a right shift by 12 bits.

$$
480000\mathbin{\text{>>}}12=117.
$$

The next operation receives **117**. We can read it as 117/65,536. If the result falls outside the signed 32-bit range, the program stores the nearest endpoint. This rule is called *saturation*. [4][5]

## Watch three remainders narrow the answer to one

[Start with no channels](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=0&zoom=0) and use **Add channel** or the right arrow. Each row keeps the integers in the allowed interval that satisfy every remainder so far.

![The candidate counts narrow from 2,101,401 to 8,209, then 32, then the single dot product 480,000.](int8-crt.png)

| Channels included | Combined modulus | Candidates in [−1,050,700, 1,050,700] |
|---|---:|---:|
| None | 1 | 2,101,401 |
| Modulo 256 | 256 | 8,209 |
| Modulo 256 and 255 | 65,280 | 32 |
| All three | 16,515,840 | **1** |

[Pause after two channels](https://nmicic.github.io/int-llm-exact-inference/#ex=article&n=2&zoom=0). Each surviving integer differs from its neighbor by 65,280. Hover over a mark or tap it to see the number. Adding modulus 253 leaves only **480,000**.

[Negate the activations](https://nmicic.github.io/int-llm-exact-inference/#ex=negative&n=3&zoom=0). The calculation first gives 16,035,840. That is outside our allowed range. Subtract 16,515,840 to get **−480,000**. Dividing by 4,096 and rounding down now gives **−118**.

The page checks the result three ways, using the step-by-step calculation, the textbook CRT formula and direct multiplication. All three use JavaScript `BigInt`. The drawing uses floating point for pixel positions. The page also runs offline if you download [the standalone HTML file](https://github.com/nmicic/int-llm-exact-inference/blob/main/viz/index.html).

## From a teaching example to inference

TinyLlama does this work for many rows of weights. When it first reads a prompt, it can also work on many token positions together. This stage is called **prefill**. Generating new tokens one at a time is called **decode**.

Our example needed three channels. In the TinyLlama tests, the two-byte checkpoint with Q16.16 activations needed seven. The original Q16.48 weights needed 13 to 15, depending on the matrix. [6]

I can prepare all the weight planes once and keep them in GPU memory. This is called *caching*. That saves work each time I reuse a matrix, but costs memory. Or I can create each plane when I need it and reuse the storage.

For batches of at least 16 prompt positions, the GPU implementation can use INT8 matrix multiplication. During single-token generation it multiplies the integer weights and inputs directly. CRT only changes how the program computes the projection dot products. The other steps, including the rotations and softmax, still have their own integer code. [2][5]

### What “exact” means here

The Euler example missed zero by eleven steps. So why do I call the inference result **exact**?

Once I choose the stored weights, scales, rounding rules and limits, I can write a straightforward program that computes the answer. I call that program the *integer reference*. A faster version has to reproduce every next-token score, also called a *logit*, down to the last bit.

On 64 TinyLlama prompts, the optimized CPU code and both GPU versions of the byte-splitting method below each matched **all 28,160,000 reference scores**. [5][22]

Comparing the integer model with the original floating-point model asks a different question. Did rounding the weights and changing the arithmetic affect the words it chose? On 768 predictions from WikiText-2, the integer model and PyTorch BF16 picked the same token **750 times**. [22]

### Why I use integer arithmetic

If two versions disagree, I can look for the first integer that differs. Did a weight round up? Did a sum overflow? Did the code round a negative result toward zero instead of down? I can test each question separately.

Floating-point programs can also give repeatable results. The order of additions can matter, and combining a multiply and an add into one operation can change where rounding occurs. [8] Here I chose the integer rules first so I could change the implementation and check each score against the same answer.

## When byte decomposition was faster

There is another way to fit 1,001 and 700 into small multipliers. Split each number into two signed bytes, often called *limbs*. [7][19]

$$
1001=4\times256-23,\qquad 700=3\times256-68.
$$

Multiply the two high bytes, 4 and 3. That product counts 256² times. Each mixed pair counts 256 times. The two low bytes, −23 and −68, count once. Add the four contributions.

$$
12\times256^2+(-272-69)\times256+1564=700700.
$$

The result is exactly 1,001 × 700. For a full dot product, the GPU can group terms with the same place value.

| Method | What the small numbers mean | How I recover the sum |
|---|---|---|
| CRT | Remainders for different divisors | Combine remainders and pick the answer in range. |
| Byte limbs | Digits in different positions | Multiply by the place values and add. |

On the RTX 5090, byte limbs won **10 of 12** TinyLlama prefill comparisons. Cached CRT won twice, both at 256 prompt tokens with Q16.48 state. Its setup memory in those cases was 3.0 to 3.4 times that of cached byte limbs. [6]

For the two-byte checkpoint I timed a 64-token prompt and 32 generation steps on the RTX 5090. The table shows medians over ten requests with the model already loaded. [17][22]

| Runtime and prefill method | Prefill (ms) | Whole request (ms) | GPU memory added at setup (GB) |
|---|---:|---:|---:|
| Integer, cached byte limbs | 3.70 | **53.89** | 3.71 |
| Integer, cached CRT | 5.94 | 56.08 | 8.64 |
| PyTorch BF16 | 4.22 | 93.30 | 2.54 |

Both integer runs generated tokens the same way. Generation took about 93% of the byte-limb request. Switching from CRT to byte limbs saved about 2.2 ms overall. PyTorch BF16 took 1.73 times as long for this request, but processed long prompts faster on this GPU. [Timing study](https://huggingface.co/blog/nmicic/int-llm-exact-inference)

## Back to the original question

I started with a half turn and got **−11** where I expected zero. Dividing by 2⁴⁸ let me see how small that error was. In the transformer, the next operation can use the stored integer directly. Even the last step is an integer comparison. The model chose **3681**. We read **Paris**.

## Try the arithmetic yourself

The example uses Python integers for the wide arithmetic. It checks the INT8 input and INT32 accumulation limits explicitly.

`pow(P, -1, m)` computes an **integer modular inverse**. This syntax is available in Python 3.8 and later. [9]

```python
from math import gcd, prod

def centered(value, modulus):
    r = value % modulus
    return r - modulus if r >= (modulus + 1) // 2 else r

def crt_dot(weights, activations, moduli):
    weights, activations = tuple(weights), tuple(activations)
    moduli = tuple(moduli)
    if not moduli:
        raise ValueError("Need at least one modulus")
    if not weights or len(weights) != len(activations):
        raise ValueError("Need equally sized, nonempty input vectors")
    if len(weights) * 128 * 128 > 2**31 - 1:
        raise ValueError("The conservative INT32 channel bound is too large")

    bound = sum(map(abs, weights)) * max(map(abs, activations))
    combined_modulus = prod(moduli)
    if combined_modulus <= 2 * bound:
        raise ValueError("Need more moduli for this signed range")

    r, prefix = 0, 1
    trace = []
    for m in moduli:
        if not 2 <= m <= 256 or gcd(prefix, m) != 1:
            raise ValueError("Need pairwise-coprime moduli from 2 through 256")
        w8 = [centered(v, m) for v in weights]
        x8 = [centered(v, m) for v in activations]
        assert all(-128 <= v <= 127 for v in w8 + x8)

        local_dot = sum(a * b for a, b in zip(w8, x8))
        assert -(2**31) <= local_dot <= 2**31 - 1
        residue = local_dot % m
        correction = ((residue - r) * pow(prefix, -1, m)) % m
        r += prefix * correction
        prefix *= m
        trace.append((m, w8, x8, local_dot, residue, r))

    if r > combined_modulus // 2:
        r -= combined_modulus
    return r, trace

w = [1001, -300, 200]
x = [700, 401, -502]
moduli = [256, 255, 253]
answer, trace = crt_dot(w, x, moduli)

for m, w8, x8, local_dot, residue, partial in trace:
    print(f"mod {m}: dot={local_dot}, remainder={residue}, CRT={partial}")
print("exact answer:", answer)
assert answer == sum(a * b for a, b in zip(w, x)) == 480000

# The signed reconstruction works for a negative result as well.
negative, _ = crt_dot(w, [-v for v in x], moduli)
assert negative == -480000

# Two residue channels leave too many candidates in the allowed range.
try:
    crt_dot(w, x, moduli[:2])
except ValueError as error:
    print("two-modulus check:", error)
else:
    raise AssertionError("An insufficient modulus product was accepted")
```

Expected output

```text
mod 256: dot=5888, remainder=0, CRT=0
mod 255: dot=5700, remainder=90, CRT=23040
mod 253: dot=5372, remainder=59, CRT=480000
exact answer: 480000
two-modulus check: Need more moduli for this signed range
```

## Appendix · Reproducing the integer Euler calculation

Save this program as `euler_probe.c` alongside the pinned [fp_math.h](https://raw.githubusercontent.com/nmicic/int-llm/a68f11b739a04b54b044e768505b647af8aedcb4/fp_math.h).

```c
#include <stdio.h>
#include "fp_math.h"

int main(void) {
    fp_math_init();
    fixed_t c, s, c0, s0;
    fp_sincos(FP_PI, &c, &s);
    fp_sincos(0, &c0, &s0);
    printf("one=%lld\npi=%lld\ncos=%lld\nsin=%lld\nreal_residual=%lld\n",
           (long long)FP_ONE, (long long)FP_PI,
           (long long)c, (long long)s, (long long)(c + FP_ONE));
    printf("cos_zero=%lld\nsin_zero=%lld\n", (long long)c0, (long long)s0);
    return 0;
}
```

Compile and run the native and portable configurations separately.

```sh
cc -O2 -std=c99 euler_probe.c -o euler_probe
./euler_probe
cc -O2 -std=c99 -DFP_MATH_FORCE_PORTABLE euler_probe.c -o euler_probe_portable
./euler_probe_portable
```

Both configurations produced the same output.

```text
one=281474976710656
pi=884279719003552
cos=-281474976710667
sin=0
real_residual=-11
cos_zero=281474976710667
sin_zero=0
```

Call `fp_math_init()` first so that `FP_PI` holds the computed value of π.

### Two notes on this probe

The stored π, 884,279,719,003,552, is three units below 884,279,719,003,555, the nearest integer to π × 2⁴⁸. The test misses this difference because the code subtracts the stored π from itself.

I also ran a double-precision comparison using CPython 3.13.18 and glibc 2.39 on x86-64 Linux.

```sh
python3 -c "import math; print(math.cos(math.pi) + 1, math.sin(math.pi))"
```

The real and imaginary components were

```text
0.0 1.2246467991473532e-16
```

The floating-point result is closer to zero here. I use the integer result to check that both versions of my code give the same answer.

## Code and sources

The code links point to fixed versions of the inference project (`4c6b771`), int-llm (`a68f11b`) and Cunningham chain search (`79c0869`).

1. [CRT planning and basic arithmetic — src/spike.hpp](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/src/spike.hpp).
2. [GPU projection dispatch and INT8/INT32 cuBLAS call — inference/gpu.cu](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/gpu.cu).
3. [Matrix range planning and accumulator checks — inference/plan.hpp](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/plan.hpp).
4. [Residue encoding and reconstruction — src/gpu_folded.cuh](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/src/gpu_folded.cuh).
5. [Reference equivalence and inference optimizations — inference/FAST.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/FAST.md).
6. [Numeric profiles and measured comparisons — inference/WIDTH.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/WIDTH.md).
7. [Byte decomposition kernels — inference/width.cuh](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/width.cuh).
8. [NVIDIA — Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html).
9. [Python documentation — pow](https://docs.python.org/3/library/functions.html#pow).
10. [Integer constants, initialization, and CORDIC — fp_math.h](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/fp_math.h).
11. [Euler identity test — fp_test.c](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/fp_test.c).
12. [Current Euler visualization implementation](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/viz/math/euler-complete-journey.html).
13. [p+1 positions and factor overlays](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/visualizations/p1-analysis/index.html).
14. [3D fold coordinate construction](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/visualizations/3d-fold/index.html).
15. [Source checkpoint and integer representation provenance](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/PROVENANCE.md).
16. [BF16 decoding and fixed-point checkpoint rounding](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/vendor/precision-ladder/tools/safetensors_to_mgwi.py).
17. [Release summary and request timings against PyTorch BF16 — README.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/README.md).
18. [Cunningham CPU sieve — `crt_combine`](https://github.com/nmicic/cunningham-chain-search/blob/79c08694050cf3e2c2ad9e649cf369f3fa1cb18c/src/cpu/cc_gmp_v34_bit-vector_10.c#L916).
19. [Ootomo, Ozaki and Yokota — DGEMM on Integer Matrix Multiplication Unit](https://arxiv.org/abs/2306.11975).
20. [Ozaki, Uchino and Imamura — Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique](https://arxiv.org/abs/2504.08009).
21. [Mazumder, Calotoiu and Hoefler — FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](https://arxiv.org/abs/2609.37693).
22. [Request latency tables — RESULTS.md](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/RESULTS.md).
23. [TinyLlama layer, normalization and attention — llama_int.c](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/llama_int.c#L1048-L1556).
24. [TinyLlama dimensions](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/inference/model.c#L35-L37) · [From the final layer to the highest-scoring token](https://github.com/nmicic/int-llm/blob/a68f11b739a04b54b044e768505b647af8aedcb4/llama_int.c#L2807-L2895).

The [textbook CRT checker](https://github.com/nmicic/int-llm-exact-inference/blob/4c6b7710e7fa855bd2f88cac9532565e5479172c/validation/textbook.py) uses the direct formula and Python integers to verify the sample data.

**Verification.** The browser checks all three methods on the examples and 200 generated inputs. The Python example checks positive and negative sums and rejects an insufficient modulus product. Both C arithmetic backends produced the Euler results shown here. The performance figures come from the repository’s recorded measurements.

## How to cite this work

Cite the software release you used and include the [project repository](https://github.com/nmicic/int-llm-exact-inference). The [Zenodo archive](https://doi.org/10.5281/zenodo.25017343) lists the versions and their individual DOIs. The [citation guide](https://github.com/nmicic/int-llm-exact-inference/blob/main/citation.md) includes BibTeX.
