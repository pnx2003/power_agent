"""Two terminal lost-session outcomes; actor budgets unchanged, manual VM release."""
from scripts.queue_tb83_session_refills import main,ROOT


if __name__=='__main__':
    main(((148,'write-compressor'),(153,'adaptive-rejection-sampler')),
        ROOT/'artifacts/v83_round12_session_refills_20261011.json')
