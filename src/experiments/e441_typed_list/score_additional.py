from typed_state import HERE
from score_confirm import main

if __name__=='__main__':
    # The repository scorer resets sys.argv on import. Use the folder through the environment.
    import os
    panel=os.environ['LIST_CONFIRM_PANEL']
    if panel not in ('previous_confirmation','confirmation','dialogue_confirmation'):
        raise ValueError(panel)
    main(HERE/panel,database_holdout=panel!='dialogue_confirmation')
