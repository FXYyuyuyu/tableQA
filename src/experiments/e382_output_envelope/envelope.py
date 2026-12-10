"""Recognize only a terminal transport </query> token, never delete SQL clauses."""
import re

def neutral_prefix(s):
 quote=None;line=False;block=False;i=0
 while i<len(s):
  ch=s[i];n=s[i:i+2]
  if line:
   if ch=='\n':line=False
  elif block:
   if n=='*/':block=False;i+=1
  elif quote:
   if ch==quote:
    if i+1<len(s) and s[i+1]==quote:i+=1
    else:quote=None
  elif n=='--':line=True;i+=1
  elif n=='/*':block=True;i+=1
  elif ch in "'\"`":quote=ch
  elif ch=='[':quote=']'
  i+=1
 return not (quote or line or block)

def candidate_without_envelope(sql):
 m=re.search(r'</query>\s*$',sql,re.I)
 if not m:return None
 prefix=sql[:m.start()].rstrip()
 if not neutral_prefix(prefix) or not re.match(r'(?is)^\s*(SELECT|WITH)\b',prefix):return None
 return prefix

def validated_unwrap(sql,db_path):
 prefix=candidate_without_envelope(sql)
 if prefix is None:return None
 from mtsql.gen.sql_guard import validate_sql
 result=validate_sql(prefix,db_path,policy='strict')
 return result.sql or None
