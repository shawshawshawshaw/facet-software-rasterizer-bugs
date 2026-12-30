Valid runs on version 2 of the task. They are void, because version 3 changed a text that the model sees.
Results on version 2, both solved: claude-haiku-5-5-1 0.9318, claude-sonnet-5-6-2 0.9932. (claude-sonnet-5-6-1 was on version 1.)

What changed: version 2 had put conditions on the limit in clause 7.3 of docs/CONTRACT.md. The final message of claude-sonnet-5-6-2 describes a scene that meets them and still breaks the limit: triangles that face away count but cost nothing. The reference solution needs up to about half of a first frame in such scenes (runs/validation/v3/redraw-cost.txt). Version 3 gives no general conditions any more but names the two scenes that are measured, those of test_14. Nothing else changed.

Version 3 was dropped later as well, because it was too easy (see runs/void-v3). "The same in all versions" above means versions 1 to 3; version 4 is a harder task.
