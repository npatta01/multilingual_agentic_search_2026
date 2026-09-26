# Deep-research context tuning canary

## Decision

Retain the larger focused-researcher context thresholds and the 300-second
provider inactivity timeout. Keep the 65,536 completion-token ceiling. Reject
the attempted 128,000-token ceiling because the lead call remained active for
more than six minutes without completing.

## Hypothesis

The 40,000-token summarization threshold was causing compaction thrashing. A
later threshold, more retained messages, and less aggressive tool-result
clearing should preserve research state while reducing summary calls.

## Inputs and identity

- Case: `cy-553`, reused for comparison with the completed historical canary.
- Code: `b1d27341dfa59bada83ab7f2821319d76cf08f5d`.
- Models: Luna Pro high for lead/finalizer, Luna high for researchers, Luna
  medium for readers.
- Retrieval: warm RunPod service using the existing hybrid reranked backend.
- Retained candidate: 160,000-token compaction trigger, 16 retained messages,
  100,000-token tool-context trigger, four retained tool results, 65,536 output
  tokens, and a 300-second provider timeout.
- Private artifacts: `artifacts/private/deep-research-config-canary-b1d2734/`.

## Result

| Metric | Historical canary | Retained candidate |
|---|---:|---:|
| Exact answer | Femi Aghedo | Femi Aghedo |
| Terminal state | completed | completed |
| Runtime | 899.6 s | 792.1 s |
| Model calls | 148 | 164 |
| Summarization calls | 52 | 8 |
| Searches | 25 | 37 |
| Reads | 8 | 19 |
| Researcher reports | 3 | 6 |
| Findings in final lead packet | 27 | 75 |
| Cached input tokens | 456,182 | 2,570,426 |
| Reported model cost | $0.36384 | $0.54435 |

The retained candidate produced a stronger final explanation with two cited
documents and preserved all 75 findings in the final lead packet. It completed
without model, provider, schema, truncation, or fallback errors. All 2,066
trace parent references resolved to recorded run IDs. The organizer record had
37 retrieval rounds and passed the pinned MAST per-record validator with zero
issues.

The extra cost came from six substantive verification assignments rather than
summary thrashing. The 37 search queries were unique and investigated the
university merger, candidate identity, acquisition chain, venture backing,
institutional name link, and independent co-founder corroboration. Several
gaps remained explicit; the finalizer answered from the best supported packet
and retained the source-quality caveat.

## Rejected variant

The first candidate changed the completion ceiling to 128,000 tokens. After
one researcher report, a Luna Pro lead request remained active for more than
six minutes. The HTTP read timeout did not interrupt it because the connection
remained active. The client process was stopped, no final answer was exported,
and this output ceiling was rejected.

## Limitations

This is a one-case paired engineering check, not an accuracy estimate. The
historical comparison used an older code and prompt revision, so only the
large reduction in compaction activity and the health of the current trace are
directly established. Broader quality claims require the next bounded batch.
