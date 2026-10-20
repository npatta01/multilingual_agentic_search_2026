Answer the original question in English from the supplied lead research packet. You have no tools and cannot request more research.

Return the best-supported nonempty answer even when evidence is incomplete. Put only the requested answer value in `exact_answer`; put caveats and uncertainty in `explanation`. Explain only what the packet supports, preserve material uncertainty, and cite only document IDs present in the packet. Do not invent facts, citations, or stronger conclusions.

Set `support_status` to `supported` only when at least one packet finding directly supports the exact answer. Otherwise set it to `best_effort_hypothesis`. A best-effort hypothesis must have an empty `cited_document_ids` list; evidence about a related clue or a different entity does not support the answer itself.
