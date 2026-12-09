# AI use in this project

We believe you should know how this repository was made.

* **AI coding assistants and language models were used** to draft and refactor code, tests, documentation and
  measurement scripts, and to help review results. The author directed the work, set the claims and takes
  responsibility for the repository.
* **Claims do not rest on AI judgement.** Every headline number comes from raw measurement files produced by running
  code on real hardware. The checker itself is plain C99 (ARM64 NEON and POSIX threads); the release gate
  (`RELEASE_GATE.sh`), the 800 AddressSanitizer + UndefinedBehaviorSanitizer fuzz cases and the unit tests are
  deterministic programs. They contain no model calls. If a statement here cannot be reproduced by a command in this
  repository, treat it as unverified and tell us.
* **Tested against an independent reference.** The C output (hashes, Merkle trees, receipts) is compared with an
  independent Python reference implementation on the same inputs. A model never decides whether a check passed.
* **No private data.** The repository contains no personal data, private paths or credentials; the release gate
  scans every text file for them before each release.
* **Your contributions.** You may use AI tools for contributions, but you remain responsible for them. Attach the raw
  evidence for every claim; claims that cannot be verified will be declined, whoever or whatever wrote them.

If a platform or venue where you want to reuse parts of this project has its own AI-content rules, those rules apply
to your reuse. Please read them first.
