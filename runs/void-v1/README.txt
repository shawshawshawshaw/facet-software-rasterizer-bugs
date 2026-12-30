Valid runs on version 1 of the task. They are void, because version 2 changed a text that the model sees.
Results on version 1, all solved: gpt-5.6-sol-1 0.9932, claude-opus-5-5-1 0.9932, claude-sonnet-5-6-1 1.0.

What changed: clause 7.3 of docs/CONTRACT.md limited the time of a small redraw to a quarter of a first frame without saying where the triangles may be. If nearly the whole scene lies in the tiles that are redrawn, no renderer can do that; the reference solution needs about as long as for a first frame (runs/validation/v3/redraw-cost.txt). The final messages of gpt-5.6-sol-1 and claude-sonnet-5-6-1 both point this out. Version 2 added conditions, which were still not enough (see void-v2); version 3 names the scenes that are measured. The hidden tests, the shipped code, the reference solution, the scorer and the instruction are the same in all versions; the FROZEN lists differ only in the contract, its copy in tests/original and its checksum in tests/manifest.json.
gpt-usage.jsonl: what the relay reported for the GPT runs, including the interrupted ones.

Version 3 was dropped later as well, because it was too easy (see runs/void-v3). "The same in all versions" above means versions 1 to 3; version 4 is a harder task.
