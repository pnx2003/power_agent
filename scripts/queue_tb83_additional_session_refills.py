"""One refill each for two newly observed provider session failures."""
from scripts.queue_tb83_session_refills import main, ROOT


if __name__ == '__main__':
    main(((148,'fix-ocaml-gc'),(153,'feal-linear-cryptanalysis')),
        ROOT/'artifacts/v83_additional_session_refills_20261011.json')
