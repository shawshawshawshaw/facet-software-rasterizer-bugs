All nine official runs on version 3 of the task: three each of claude-opus-5-5, claude-sonnet-5-6, claude-haiku-5-5. All nine solved it.

Opus 0.9795, 0.9932, 0.9932; Sonnet 1.0, 0.9932, 1.0; Haiku 0.9182, 0.9318, 0.9386.

Why they do not count: nothing was wrong with version 3 and the runs are valid, but it was too easy (our bid promised at most 50% solved). The owner of this account decided on 2026-12-29 to make the task harder. That changed the contract, the shipped code and the hidden tests, so these results say nothing about version 4.
The evidence for version 3 is in runs/validation/v3, its checksums in runs/FROZEN-v3.sha256. Texts written then call the image facet-task.
