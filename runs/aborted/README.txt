Runs that did not finish for reasons outside the model. They are not results.
gemini-3.1-pro-preview-q1: the endpoint kept answering HTTP 429 (Resource exhausted). After 11 answers from the model and 23 minutes, twelve requests in a row were refused and the run ended. The automatic grading of the unfinished files gave 0.05.
gemini-3.1-pro-preview-q2: HTTP 429 from the first request on; stopped by us, no model output. Files written while it was being stopped are in after-stop.
Afterwards the number of retries in harness/gemini_loop.py was raised from 12 to 40. The prompt and the task did not change.
gpt-5.6-sol-q2: the relay stopped answering after 6 commands, then refused with "insufficient credits" (our account there had run out). No file was changed. The automatic grading of the untouched files gave 0.0167.
gpt-5.6-sol-q3: "insufficient credits" on the first request; no model output.
gpt-5.6-sol-q4: after 27 minutes and 25 commands the relay refused again with "insufficient credits", while the model was checking its finished work. It had not ended its turn, so the run is not counted, but the files it left pass all 15 hidden tests (graded 0.9795, resolved).
gpt-5.6-sol-q5: "insufficient credits" on the first request; no model output.
After these runs we stopped using both models: claude-sonnet-5-6 and claude-haiku-5-5 are tried three times each instead. The only valid GPT run is on version 1 of the task (runs/void-v1); there is no valid Gemini run.
