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
pg anchor verify day.ots --sth sth.json --block-header <160 hex | file>
pg anchor verify day.ots --digest <64 hex>
```

The proof must timestamp exactly the digest with SHA-256 as its file hash operation. Results:

| Status | Meaning | Exit |
|---|---|---|
| `pending` | only calendar attestations; not yet in Bitcoin. Upgrade the proof later (`ots upgrade`). | 3 |
| `unverified` | the proof claims a Bitcoin block, but no header was supplied, so **nothing about Bitcoin was checked**. Never reported as anchored. | 3 |
| `verified` | the commitment equals the Merkle root of the supplied 80-byte header, and the header's proof of work meets its own difficulty target. | 0 |

The tool never fetches anything. Get the header for the attested height from a source you
trust, for example your own Bitcoin node:

```
bitcoin-cli getblockheader "$(bitcoin-cli getblockhash <height>)" false
```

That the header is on the Bitcoin best chain at that height rests on **where you got it**
(your node, or an explorer you choose to trust); the tool checks the header's internal
consistency and the commitment, not chain membership. The `ots verify` command of the
OpenTimestamps client can do the same lookup against a local node.

Caps: proof files at most 64 KiB.
