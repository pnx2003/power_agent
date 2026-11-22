"""Resume the bounded campaign after ordinary coordinator errors."""
import time
import traceback
from scripts import explore_fcd_48h_round625 as campaign


campaign.prepare()
while not (campaign.D/'finished.json').exists():
    try:
        campaign.main()
    except Exception as error:
        campaign.write(campaign.D/'last_coordinator_error.json',dict(at=time.time(),
            error_type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        traceback.print_exc()
        if time.time()>=campaign.read(campaign.D/'protocol.json')['deadline_epoch']:
            raise
        time.sleep(30)
