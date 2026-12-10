"""A live research entrypoint distinct from atomic resource/generation statuses."""
import datetime,json,time
from pathlib import Path
from zoneinfo import ZoneInfo
H=Path(__file__).resolve().parent
def read(p):
    try:return json.loads(p.read_text())
    except (OSError,json.JSONDecodeError):return {}
def main():
    while True:
        pilot=read(H/'workflow_status.json');full=read(H/'full_audit/workflow_status.json');vetted=read(H/'source_vetted/workflow_status.json');bank=read(H/'bank_manifest.json');review=read(H/'resource_review.json');train=read(H/'train_workflow_status.json')
        state='building_grounded_resource_pilot'
        if full:state='auditing_remaining_structural_sources' if full.get('state')=='building_pilot' else 'waiting_for_resource_review'
        if vetted:state='building_source_vetted_reflections' if vetted.get('state')=='building_pilot' else 'waiting_for_resource_review'
        if bank.get('approved'):state='resource_approved_waiting_train' if not train else train.get('state','running')
        if full.get('state')=='pilot_failed' or pilot.get('state')=='pilot_failed':state='resource_infrastructure_failed'
        if review.get('quality_gate')=='FAIL' and full.get('state') in ['pilot_complete_waiting_review','stopped_for_vetted_source_trial'] and vetted.get('state')=='pilot_complete_waiting_review':state='resource_quality_failed'
        value=dict(state=state,resource_pilot=pilot,full_source_audit=full,source_vetted_reflections=vetted,bank=bank,train=train,updated_at=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),no_single_chain_accuracy_gate=True)
        p=H/'research_status.tmp';p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(H/'research_status.json')
        if state in ['complete','resource_quality_failed','resource_infrastructure_failed'] or train.get('state') in ['failed','dev_failed']:return
        time.sleep(30)

if __name__=='__main__':main()
