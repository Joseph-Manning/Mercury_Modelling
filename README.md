Model_1.py creates an envelope varying Rcmb and layer densities to match the min, mean and max observed planet parameters
interior_v6.py is my model_2 "under the hood" code. It calculated the temperature and thus state of the interior of a planet and takes layer properties as input.
  when run on its own, it uses data from the Earth which I used to validate the program.
  Alternatively, interior_v6 can be driven by mercury_envelope_v3.py, which creates a grid of input parameters, which is then solved and each model is compared
  to the allowed window (exact for mass, 1 standard deviation for MoI factor).

Burnman_.py files contain scripts used to model a planet using BurnMan python library.
