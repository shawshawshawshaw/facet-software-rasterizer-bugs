Trials of difficulty on a second draft of version 4, before it was frozen. They are not official results.

The draft had A, B, C (see ../pilot) and D: no value of a texture is looked up twice, whichever object, triangle, sample or frame asks for it (7.6).
claude-opus-5-5: solved, 0.9643. claude-haiku-5-5: not solved, 0.775, 12 of 15 hidden tests (11, 13, 15 failed). The failures are a real defect: setting Renderer.camera makes everything be redrawn although the camera has the same numbers (contract 7.2).
Because one of the two solved it, E was added: the work of a frame after a small change has a limit (7.3). That was the last addition. No model was tried on E before version 4 was frozen, so the official runs are the first ones on it.
Two earlier starts of this pair stopped before any model ran, because the program harbor was not on the search path.
PACKAGE.sha256: checksums of the draft.
