# Compression and structured weights

A **small demonstration of exact arithmetic on structured matrices**, plus a [summary of historical experiments](RESULTS_V24_V29.md). The runnable examples use invented integer data and the Python standard library. They do not load a language model, replay a cloud experiment, or reproduce a hardware measurement.

From the candidate's root directory, with Python 3.10 or later:

```text
python -B -X utf8 -m compression.demo
python -B -X utf8 -m unittest -v compression.test_demo
```

The examples check three distinct ideas:

- **Selective access.** Ten 8×8 factors give a Kronecker product with (8^{10}) rows and columns, or (2^{60}) logical entries. To answer one query, multiply the selected factor entries using the row and column's base-8 digits. The demo sums four such products. Small asymmetric cases are checked against explicit block multiplication.
- **Rank is not storage size.** For (X_{ij}=i-j+1), rows are sums of a function of (i) and a function of (j). The rank is 2 for side length at least 2. Applying ReLU elementwise gives a lower-triangular matrix (L) with unit diagonal, hence full rank. One entry of (H L H^mathsf{T}), with (H) the unnormalized Sylvester Hadamard matrix, can still be computed from running signed prefix sums and moments. The test compares every entry for small side lengths with a direct calculation.
- **Error depends on inputs.** A constant correction fitted to the mean residual on one invented calibration set reduces error on new inputs from the same regime. On a deliberately shifted set, the same correction makes the squared error four times worse. This demonstrates dependence on the input distribution, not the strength of any trained model or codec.

## What the numbers mean

A decoder using exactly (B) bytes of changeable data can distinguish at most (2^{8B}) different encoded states, with its algorithm and side information fixed. For (N) arbitrary (b)-bit values, lossless reconstruction of **every** array requires at least (Nb) bits. Headers, lookup tables, seeds that change with the target, and target-specific decoder changes count too. If the record length varies and conveys information, account for it rather than treating it as free.

At a decimal 2 GB limit, this gives at most 16 billion independent bits or one billion arbitrary 16-bit patterns before any overhead. One quintillion ((10^{18})) arbitrary FP16 patterns would require (2	imes10^{18}) bytes. A compact generator can define values at that many addresses only by imposing structure, not by storing that many independent unknown values.

A sum of four terms, each a Kronecker product of ten 8×8 factors, specifies (4	imes10	imes8^2=2{,}560) factor slots. If serialized as plain 16-bit values those slots alone would occupy 5,120 bytes, not including metadata or the rest of the model. The Python demo uses ordinary Python integers, not a 5,120-byte runtime or model file. Some factor configurations describe the same matrix, so a slot count is not even a claim of unique continuous degrees of freedom.

Addressing one entry, producing a full dense result, and running a language model are separate problems. Report file bytes, peak process RAM, measured board VRAM, context length, scratch and cache, and elapsed time separately. A compact file can still require a dense activation, working buffers, or full expansion. No example in this directory is evidence of quality comparable to GPT, whole-model compression at unchanged quality, or operation within physical 2 GB VRAM.

The tests cover exact small examples and specified input errors, not independent replication of the investigations below. No weights, texts, raw traces, or original result files are bundled.
