# Anchoring (OpenTimestamps, Bitcoin)

Once a day the hosted service timestamps one 32-byte hash, the `root_hash` of that day's
[signed tree head](transparency-log.md#signed-tree-head-sth), with
[OpenTimestamps](https://opentimestamps.org/), which commits it to the Bitcoin blockchain.
**Only that hash** leaves the service: never Scorecards, traces, agent data or personal data.
Code: `provingground.trust.anchor`.

## What it proves
That the digest existed no later than the time of the Bitcoin block. It proves existence at a
time, **not correctness**: it says nothing about whether any Scorecard behind the log is right.
It is not a cryptocurrency feature; no tokens are involved.

## Install
Proof parsing uses the reference `opentimestamps` Python library (LGPL-3.0-or-later; depends
on `python-bitcoinlib`, LGPL-3.0-or-later, and `pycryptodomex`). It is an optional extra and is
imported only by `pg anchor`; the Apache-2.0 core does not depend on it. See
[`THIRD_PARTY_NOTICES.md`](https://github.com/anandprivate06/proving-ground/blob/main/THIRD_PARTY_NOTICES.md).

```
pip install 'vexlari-proving-ground[anchor]'
```

## Verify

```
pg anchor verify day.ots --digest <64 hex>
pg anchor verify day.ots --sth sth.json --header <160 hex | file> --expected-block-hash <64 hex>
```

The proof must timestamp exactly the digest with SHA-256 as its file hash operation. Results:

| Status | Meaning | Exit |
|---|---|---|
| `pending` | only calendar attestations; not yet in Bitcoin. Upgrade the proof later (`ots upgrade`). | 3 |
| `unverified` | the proof claims a Bitcoin block, but either no header was supplied or the header was **not authenticated** by a trusted block hash. Nothing about Bitcoin is established. Never reported as anchored. | 3 |
| `verified` | the commitment equals the Merkle root of the supplied 80-byte header, the header's double-SHA-256 hash equals the block hash you passed with `--expected-block-hash`, and its proof of work is within the Bitcoin mainnet range and met. | 0 |

### Why a trusted block hash is required
A header's own proof of work does not authenticate it: anyone can build a header that commits
to the proof and meets a low difficulty target, cheaply. The verifier therefore rejects
targets easier than the mainnet limit (`nBits` 0x1d00ffff) and reports `verified` only when
the header hashes to a block hash **you** obtained from a source you trust. The trust in the
result is exactly the trust in that hash.

The block **height** shown comes from the attestation inside the proof; the header neither
contains nor proves it. Look up the hash for that height yourself, for example on your own
Bitcoin node:

```
H=$(bitcoin-cli getblockhash <height>)
pg anchor verify day.ots --digest <hex> --header "$(bitcoin-cli getblockheader $H false)" --expected-block-hash $H
```

The tool never fetches anything and does not check that the block is on the Bitcoin best chain;
that rests on where you got the hash (your node, or an explorer you choose to trust). The
`ots verify` command of the OpenTimestamps client can do the lookup against a local node.

Caps: proof files at most 64 KiB.
