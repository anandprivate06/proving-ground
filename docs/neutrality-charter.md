# Axtrue Neutrality Charter, v0.1

**Draft v0.1, counsel review pending.** 7 Dec 2026. Published so the public can read it and challenge it before it is final. **It is not yet in force:** it takes effect at v1.0, after counsel review and before the first independently issued Scorecard. Every item marked `[verify]` needs counsel to confirm it. Comments: open an issue or pull request in the Proving Ground repository (https://github.com/anandprivate06/proving-ground).

Proving Ground by Axtrue produces **evidence, not certification**. This charter sets out how we keep that evidence independent of the people who pay for it, and how anyone can check that we did.

---

## 1. Purpose and scope
1.1 This charter covers every evaluation that Axtrue runs, signs or publishes. That includes paid evaluations, founding-partner pilots, re-certification runs, hosted issuance, the transparency log and the public suites and tier definitions.

1.2 It does not cover runs that third parties make themselves with the open-source harness. Those runs are self-assessed by design (ADR-0008) and can never carry a tier above Tier 1.

1.3 If this charter conflicts with a customer contract, the charter wins. Every contract will say so `[verify]`.

## 2. Definitions
- **Evaluated party:** the organisation whose agent or model is evaluated. It is often the party that pays.
- **Relying party:** anyone who uses a Scorecard to make a decision, for example a bank's second-line model-risk team, internal audit, or a customer of the evaluated party.
- **Issuer:** Axtrue acting as signer of an independently issued Scorecard.
- **Method:** the public suites, scoring rules, safety floor, tier definitions and comparability rules, as versioned in the open-source repository.

## 3. Independence rules
3.1 **The fee doesn't depend on the outcome.** Prices are fixed before the run and stated in the engagement letter. A pass, a fail, a re-run or a dispute never changes the fee. No bonus, discount or refund depends on the verdict.

3.2 **No consulting on fixes for an agent we evaluate.** We report findings and reproduction seeds. We don't design, build or tune the evaluated party's fixes for the same agent. That restriction runs from scoping until 12 months after the last signed Scorecard for that agent `[verify period with counsel]`. Generic, public guidance (for example our published method) is allowed.

3.3 **Results are never negotiated.** An evaluated party may correct factual errors in the setup, such as the wrong endpoint or the wrong tool definitions, before the run. It may not change scenarios, thresholds or verdicts after seeing results. A corrected setup is a new, separately recorded run, and both runs stay on record.

3.4 **We never turn a fail into a pass on request.** A Scorecard is never re-issued with a different verdict for the same run. Disputes follow section 9.

3.5 **The method is published before it is used.** Every public suite, scoring rule and tier threshold used in an issued Scorecard is public and versioned before the run. Holdout scenarios are the only exception (3.6).

3.6 **Holdouts are committed but not disclosed.** Hosted holdout scenarios are kept private so agents can't be tuned to them. Their hash is published before use, so anyone can later check that the scenarios weren't changed after the fact. On written request, holdout content is disclosed under a standard non-disclosure agreement to a relying party's reviewer or to the external reviewer (section 10) within 10 business days `[assumption, not yet decided]`.

3.7 **Same rules for everyone.** No customer gets a private variant of a public suite that is then presented as the public suite. Client-specific scenarios are labelled as such in the Scorecard.

## 4. Who pays and who relies
4.1 Every independently issued Scorecard names the party that paid for the evaluation, if any. This applies once hosted issuance is live; today's Scorecard schemas have no payer field, and adding one is a separate change.

4.2 A relying party may contact us to confirm that a Scorecard is genuine and unrevoked. We don't charge for this, and the offline check needs no contact with us at all (`pg verify`).

4.3 We tell relying parties about known limits: the scenarios are a proxy for production use, tools are fakes, and thresholds are `[VALIDATE]` placeholders until expert review.

## 5. What we won't do
- Certify, accredit, attest or give an audit or legal opinion. We don't claim compliance with any law or standard; we say "maps to".
- Guarantee a pass, or sell an outcome.
- Tie a fee to a verdict (3.1).
- Consult on fixes for an agent we evaluate (3.2).
- Sell rankings, leaderboard placement or "sponsored" results.
- Turn a fail into a pass on request, or suppress a run from the record we keep (3.3, 3.4).
- Issue any token or offer anything crypto-financial. Public anchoring, where it is used at all, covers hashes only (ADR-0022).
- Evaluate an agent for an organisation where a founder, employee or advisor has an unmanaged conflict (section 6). This includes a founder's current or former employer and entities under its control, unless written clearance exists. Other counterparties are handled through the conflict register (section 6). `[verify with counsel]`

## 6. Conflicts policy
6.1 **Conflict register.** We keep a register of every relationship between Axtrue, its founders, staff, advisors and investors on one side and evaluated parties on the other. That covers equity, board seats, employment, consulting, family relationships and commercial contracts. The register is reviewed before each engagement, and a summary is published with each charter version. An evaluated party is named only with its consent; otherwise the entry gives the type of relationship and the sector.

6.2 **Recusal.** Anyone with a registered conflict takes no part in scoping, running, reviewing or signing that evaluation.

6.3 **Disclosure on the Scorecard.** If a conflict exists and the evaluation still goes ahead, the Scorecard states the conflict in plain words.

6.4 **Refusal.** We decline an engagement if the conflict can't be managed by recusal and disclosure.

## 7. Investors and strategic partners
7.1 **Strategic investors are passive.** Any investor that builds, sells or deploys AI agents, or that might be evaluated by us, is a passive minority holder and gets:
- at most 10% each, and at most 20% combined, on a fully diluted basis;
- no board seat and no board observer seat;
- no veto or consent rights over the method, suites, thresholds, issuance or any individual result;
- no right of first refusal or other exclusivity over Axtrue;
- no early, exclusive or privileged access to any evaluation, holdout, Scorecard or customer evidence;
- no data rights over evaluation data.

7.2 **Disclosure.** Strategic holdings are disclosed in the conflict register summary. If such an investor is evaluated, the Scorecard says so.

7.3 No side letter may conflict with section 7. Counsel to confirm `[verify]`.

7.4 **Change of control.** We commit to putting a condition into any sale agreement that the acquirer either adopts this charter for existing Scorecards or lets us revoke the issuer keys and publish a final signed tree head, so that existing Scorecards stay verifiable and nobody can issue new ones in Axtrue's name (section 8.5). `[verify with counsel: may need to sit in constating documents or investor agreements]`

## 8. Key custody and the witness
8.1 **Production signing key.** The plan is that the production key is held in a cloud HSM-backed key store, is never exported, and can be used only by the issuing service through a scoped identity. No production key has been pinned: the open-source pinned keyset is empty in 0.4.2, so no independently issued Scorecard exists yet.

8.2 **Key ceremony.** Status: **key ceremony pending, with an outside witness.** Generating and pinning the production key will be recorded with at least one person present from outside the founders, either an independent advisor or the external reviewer (section 10), named in the ceremony record. If a key has been generated before the ceremony, it is not pinned and is replaced by one made under the ceremony. The public key is then published in the open-source keyset through a signed release.

8.3 **Rotation and revocation.** Revoking a single credential is documented today ([credentials](trust/credentials.md)): its status is flipped in the W3C Bitstring Status List. Key revocation (marking every Scorecard a revoked key signed), its transparency-log entries and the rotation schedule will be published at the key ceremony, before the first production key is pinned.

8.4 **The witness.** Every independently issued Scorecard will be recorded in an append-only transparency log (RFC 6962 style); the log is not live yet. Witnesses record each signed tree head and reject any history that forks or shrinks, so a silent edit is detectable even if we make it. What runs today, and what is planned:

| Layer | Status on 7 Dec 2026 |
|---|---|
| **Sigstore Rekor (public log).** Every Proving Ground release is signed keyless with Sigstore, which records the signature in the public Rekor log (https://docs.sigstore.dev/logging/overview/) | **In use for software releases.** Recording Scorecard issuance events in Rekor is planned with hosted issuance |
| **Daily OpenTimestamps anchoring** of the log's tree-head hash (hashes only, never results or data; https://opentimestamps.org/) | **Built, off in production; being enabled.** Verification (`pg anchor verify`) ships in the open-source package |
| **Public tree-head witness.** A daily public workflow in the open-source repository (`pg trust witness`); anyone can run the same command and keep their own copy of the history | **Scheduled daily** (`.github/workflows/sth-witness.yml`); a no-op until the log is live. It is operated by us, so it is not yet independent |
| **Canadian academic co-witness.** A university researcher runs the witness on their own infrastructure and publishes what they see | **Planned**, with an academic partner (being recruited; no date committed) |
| **Other independent witnesses.** Relying parties, audit firms, or a witness network using the C2SP witness protocol (https://github.com/C2SP/C2SP/blob/main/tlog-witness.md) | **Planned options**; none signed `[verify compatibility]` |

8.5 **Wind-down.** If Axtrue stops issuing, we publish a final signed tree head, revoke the issuing key and leave the verification tools and the public key in the open-source repository, so existing Scorecards stay checkable without us.

## 9. Disputes and corrections
9.1 Anyone may challenge a Scorecard by writing to the published contact `[contact TBD by founder]`.

9.2 Verification is free and offline. On request we re-run the same suite version, seed and agent version and publish the outcome, within reason (repeat or frivolous requests are at our discretion). If the original was wrong because of our error, we revoke it, issue a corrected Scorecard and record both in the log.

9.3 If the evaluated party disagrees and we don't, the evaluated party may attach a short statement to the Scorecard record. The verdict doesn't change.

9.4 Scoring bugs are disclosed publicly once fixed, with the affected Scorecards listed.

## 10. External review
10.1 An external reviewer reviews compliance with this charter once a year. That can be an advisor without a commercial relationship to any evaluated party, an academic, or an audit firm, chosen before this charter reaches v1.0 and named in it. The review summary is published.

10.2 Until the advisors are signed, there is no external reviewer, and we say so. Until then the key ceremony (8.2) cannot happen with a reviewer, so it waits for an independent advisor.

10.3 **Path to a neutral body.** Once the advisory board exists, we intend to move the ownership of public suites and tier definitions to a body that Axtrue doesn't control alone, such as a multi-stakeholder working group or a foundation `[verify feasibility; no commitment on timing]`.

## 11. How the charter changes
11.1 Changes are proposed as a public pull request with at least 30 days for comment `[assumption, not yet decided]`, except security fixes.

11.2 A change takes effect only with a new version number and a published changelog. Scorecards issued under an earlier version keep that version's rules.

11.3 No change can apply retroactively to an issued Scorecard.

11.4 From v1.0, weakening sections 3, 5, 7 or 8 needs the external reviewer's written opinion, published with the change.

## 12. What this charter does not do
It doesn't make our evidence correct. Correctness comes from the published method, expert validation of thresholds (currently `[VALIDATE]`), and the reviewer's own re-run. The charter makes our independence checkable and our mistakes visible.

---
Change log: v0.1 (7 Dec 2026): first draft for counsel review. Related: [trust layer](trust/index.md), [witness](trust/witness.md), [anchoring](trust/anchoring.md), [ADR-0008](adr/0008-self-assessed-vs-verified.md) (self-assessed vs verified), [ADR-0011](adr/0011-trust-layer.md) (trust layer), [ADR-0022](adr/0022-trust-layer-optional-anchoring.md) (optional anchoring).
