"""Keep the locked development reserve from the unused training inventory separate."""
from pathlib import Path
import live_soft as soft
import live_capture as live
from block_parity import require

RESERVE='b6c33b0fa12324d54800244b7e72aceb9bd2d32455b1ee5b0056439e75fb3177'
if __name__=='__main__':
    soft.configure()
    live.SPLITS['reserve_validation']=live.SPLITS['train']
    select=live.select_prompts
    def reserved(a,tok,context):
        require(a.split=='reserve_validation' and live.bench.sha(a.prompts)==RESERVE and
                not a.ids and a.limit==120,'must use entire pre-registered continuation validation pool')
        return select(a,tok,context)
    live.select_prompts=reserved
    pin=live.pin
    def add_pin(out,fields):
        return pin(out,dict(fields,reserve_driver=live.bench.sha(Path(__file__)),reserve=RESERVE))
    live.pin=add_pin
    live.main()
