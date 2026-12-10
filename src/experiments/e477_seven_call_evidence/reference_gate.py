"""Gate extra evidence on an explicit reference to the preceding turn."""
import re
from e477_common import execute,ranked_groups

ANAPHORA=re.compile(
    r'\b(?:of|among|from|for|in|than)\s+(?:these|those|them)\b'
    r'|\b(?:this|that|the previous|the above|the same)\s+(?:date|amount|year|time|number|value|count|total|average|list|result|group|set)\b'
    r'|\bthan\s+(?:this|that)\s*(?:[?.,]|$)'
    r'|\b(?:these|those)\s+(?:ones|results|rows|records|entities|members)\b',re.I)


def contested_reference(ds,db,question,previous):
    if not previous or not ANAPHORA.search(question):
        return False
    groups=ranked_groups(ds,db,previous,range(7))
    viable=[g for g in groups if len(g)>=2 and execute(ds,db,previous[g[0]])[0]=='ok']
    return len(viable)>=2
