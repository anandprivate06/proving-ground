# Trust-layer test fixtures (third-party public data)

- `merkle_vectors.json`: the `testdata/inclusion` and `testdata/consistency` probes of
  [transparency-dev/merkle](https://github.com/transparency-dev/merkle) (Apache-2.0,
  Copyright Google LLC), bundled into one file with each probe's original path in `file`.
- `hello-world.txt`, `hello-world.txt.ots`: the example file and its OpenTimestamps proof
  from [opentimestamps-client](https://github.com/opentimestamps/opentimestamps-client)
  `examples/` (project licence: LGPL-3.0-or-later). Used unmodified as test data.
- `block-358391.hex`: the 80-byte header of Bitcoin block 358391 (public chain data), the
  block the proof above is anchored in.
