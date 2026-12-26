# Test data

Most test files come from the Python priwo repository (see
`tests/common/mod.rs`). This directory holds the files it does not have: the
PSRFITS files, which only the Rust and Julia priwo read.

`expected/<file>.json` holds the values every implementation must read from
each of them, in the same schema as the Python priwo's
`tests/data/expected` (see its `tests/README.md`). `tests/conformance.rs`
checks them, along with a byte-identical round-trip, and so does the Julia
`PSRFITSFiles.jl`. To regenerate them after a deliberate change, run
`PRIWO_WRITE_EXPECTED=1 cargo test --test conformance psrfits`, and review the
diff.

## `parkes_4bit.sf`

A real PSRFITS search-mode observation of the Crab pulsar (J0534+2200) from
Parkes: 4-bit samples, 4 polarisations, 416 channels, 2 sub-integrations of
2048 samples, with a `HISTORY` table.

Taken from sigpyproc3 (<https://github.com/FRBs/sigpyproc3>,
`tests/data/parkes_4bit.sf`, commit 2fc514d), under its MIT licence:

> Copyright (c) 2012–2019 Ewan Barr
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## `B1855+09.L-wide.PUPPI.11y.x.sum.sm`

A real PSRFITS fold-mode file: the NANOGrav 11-year standard profile of
B1855+09 from Arecibo/PUPPI at L-band, with 2048 bins, 1 channel and total
intensity, written by PSRCHIVE, with `HISTORY` and `POLYCO` tables.

Taken from PsrSigSim (<https://github.com/PsrSigSim/PsrSigSim>,
`data/B1855+09.L-wide.PUPPI.11y.x.sum.sm`, commit a4dec9a), under its MIT
licence:

> Copyright (c) 2018, Jeffrey S. Hazboun
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
