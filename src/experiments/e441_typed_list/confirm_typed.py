from typed_state import HERE,update
import confirm

if __name__=='__main__':
    prior=HERE.parent/'e440_list_memory/confirmation'
    confirm.main(HERE/'previous_confirmation',update,reuse=prior,replay=prior)
    used={r['db'] for ds in confirm.gen.RUNS for r in confirm.gen.read(prior/f'panel_confirm_{ds}.json')}
    confirm.main(HERE/'confirmation',update,additional_excluded=used,reuse=prior)
