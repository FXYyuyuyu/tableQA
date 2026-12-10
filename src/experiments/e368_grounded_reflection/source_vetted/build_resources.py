import importlib.util,json,os
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('vetted_source_builder',H.parent/'build_resources.py');V=importlib.util.module_from_spec(spec);spec.loader.exec_module(V)
original=V.B.prompts
def prompts(case,stage):
    messages,mapping=original(case,stage)
    if stage!='blind':messages[-1]['content']+='\n\nSource-level audit by the research assistant (same evidence for both reflection arms; it verifies only these facts, not arbitrary annotation preferences):\n'+case['source_support']
    return messages,mapping
V.B.H=H;V.B.prompts=prompts;V.B.SKIP_UNSUPPORTED_REFERENCE=False;V.B.StreamingClient.chat.__globals__['H']=H;os.environ['E364_TRANSPORT_LOG']=str(H)
V.B.REFLECT+=''' Stay within the language/schema facts established in the source audit. Explain the actual proved difference, not an unrelated speculative ambiguity. Do not discard inherited constraints when the audit traces their still-active antecedent. Do not assert that the audit certifies every superficial SQL convention. If the audited difference is not an error, state the concrete counterevidence. Retain NO_ERROR for a proposal matching the reference. A transferable lesson must state both its applicability and when not to apply it.'''
V.B.main()
