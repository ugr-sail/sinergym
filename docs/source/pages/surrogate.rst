#############################
Surrogate model environments
#############################

*Sinergym* can replace EnergyPlus with a data-driven **surrogate model** of the building as the
transition function of the environment. ``SurrogateEnv`` has the same constructor arguments,
spaces, variable names, ``info`` keys and reward functions as ``EplusEnv``, so wrappers, loggers,
controllers and the training scripts work without changes.

Currently, a surrogate of the radiant residential building with heat pump and underfloor heating
(``radiant_residential_building_hp_heating.epJSON``, Stockholm weather) is included. It is an LSTM
(3 layers, 128 units) that predicts the zone temperatures and humidities, the heat pump inlet
temperature and the heat pump electricity rate of the next 30-minute timestep from a window of the
last 24 timesteps.

****************
Environment ids
****************

The three control cases of the heat pump and underfloor heating study are available, with
deterministic and stochastic (Ornstein-Uhlenbeck noise) weather:

+--------------------------------------------------------------------------+------------------------------------------+
| Id                                                                       | Actions                                  |
+==========================================================================+==========================================+
| ``Surrogate-radiant_case1_heating-stockholm-continuous(-stochastic)-v1`` | Supply water temperature (25-45 C); the  |
|                                                                          | EnergyPlus valve control is emulated     |
+--------------------------------------------------------------------------+------------------------------------------+
| ``Surrogate-radiant_case2_heating-stockholm-continuous(-stochastic)-v1`` | Flow of the 5 circuits and supply water  |
|                                                                          | temperature                              |
+--------------------------------------------------------------------------+------------------------------------------+
| ``Surrogate-radiant_case3_heating-stockholm-continuous(-stochastic)-v1`` | Flow of the 5 circuits (water at 35 C)   |
+--------------------------------------------------------------------------+------------------------------------------+

They are defined in ``radiant_residential_building_hp_heating_case{1,2,3}_surrogate.yaml`` and are
listed by ``sinergym.ids(surrogate=True)``. PyTorch is required (``pip install sinergym[surrogate]``;
the CPU build is enough).

.. code-block:: python

    import gymnasium as gym
    import sinergym

    env = gym.make('Surrogate-radiant_case2_heating-stockholm-continuous-stochastic-v1')
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())

The observation contains the variables of the EnergyPlus environment that the surrogate can provide:
time, outdoor conditions, zone temperatures and humidities, heating setpoints (context), supply water
temperature, circuit flows, heat pump outlet and inlet temperatures and heat pump electricity rate.
Removing the supply water temperature and the flows with ``ReduceObservationWrapper`` gives the same
30 variables, in the same order, as the EnergyPlus training examples
(``scripts/train/local_confs/conf_examples/train_agent_PPO_case2_surrogate_example.yaml``), so agents
can be trained in one environment and evaluated in the other. Put ``ReduceObservationWrapper`` before
``NormalizeObservation`` if the normalization statistics must be shared between both environments.

*************
How it works
*************

Each step is one EnergyPlus zone timestep (30 minutes):

1. The context (setpoints) updated after the previous step is applied, as in ``EplusEnv``.
2. The commanded flows are converted into the flows EnergyPlus reports at the circuit inlet nodes,
   which are the flows the surrogate was trained with (``RadiantHydraulics``): a circuit only gets
   water while its zone is below ``setpoint + throttling_range / 2`` (``HalfFlowPower``); each branch
   is capped at its maximum mass flow (EnergyPlus uses the water density at 60 C) and the excess is
   distributed by the demand splitter among the branches below their maximum. In case 1, the
   EnergyPlus internal (proportional) control is emulated.
3. The surrogate predicts the state at the end of the timestep with the weather of the timestep,
   computed from the episode EPW file exactly as EnergyPlus does (sub-hourly interpolation, solar
   radiation set to zero while the sun is down, rain from the present weather codes).
4. The observation and the reward are computed.

The surrogate needs real rows to start. At each reset, one of the initial histories delivered with
the model (first simulated day, 1 October, of real episodes) is used, so the agent takes control on
2 October and an episode of the default run period (1 October - 30 April) has 10128 steps
(``timestep_per_episode``). A history can be chosen with ``options={'history_index': i}`` or given
with ``options={'initial_history': rows}``. If the run period starts later (``building_config:
runperiod``, for example 15 November - 15 March), the days in between are simulated with a
rule-based controller. The episode is truncated at the end of the run period or if the surrogate
diverges (``info['surrogate_diverged']``). ``info['surrogate_ood_inputs']`` and
``info['surrogate_ood_outputs']`` count values outside the training data.

**************
Configuration
**************

The ``surrogate`` section of the environment YAML selects the ``SurrogateEnv`` entry point and the
``Surrogate`` id prefix:

.. code-block:: yaml

    surrogate:
      directory: radiant_residential_building_hp_heating  # in sinergym/data/surrogates
      model: lstm_f0_eq_s0.pt                              # TorchScript (or .pt2, torch.export)
      config: surrogate_config.json
      initial_histories: historias_iniciales.npz
      history_keys: [caso2]
      history_start: [10, 1]
      supply_water_temperature: 35.0   # when it is not an action
      circuits:
        flow_rate_living:
          radiant_system: FirstFloor:LivingRoom Radiant surface
          zone_temperature: air_temperature_living
          setpoint: heating_setpoint_living
        # ... one entry per circuit

Maximum flows, setpoint control type, throttling range and splitter order are read from the
building model after applying ``weather_conf``.

***********
Validation
***********

``scripts/surrogate/compare_surrogate_eplus.py`` runs both environments with the same controller,
weather noise and setpoint sequence (the surrogate starts from the EnergyPlus rows of the first
day) and compares the trajectories. Results for a full episode (10128 steps, stochastic weather):

+-------------------------------------+-------------------+-------------------+-------------+-------------+
| Controller                          | Zone temperature  | Energy (E+ /      | Comfort     | Return      |
|                                     | RMSE (C)          | surrogate, kWh)   | violation   | difference  |
+=====================================+===================+===================+=============+=============+
| Rule-based, case 2, setpoints p=0.05| 0.11 - 0.21       | 1863 / 1863       | +0.9 %      | -1.2 %      |
+-------------------------------------+-------------------+-------------------+-------------+-------------+
| Rule-based, case 3, setpoints p=0.05| 0.14 - 0.22       | 1841 / 1851       | -3.0 %      | +0.6 %      |
+-------------------------------------+-------------------+-------------------+-------------+-------------+
| PPO agent, case 1, fixed setpoints  | 0.11 - 0.20       | 1968 / 1942       | -1.2 %      | -0.6 %      |
+-------------------------------------+-------------------+-------------------+-------------+-------------+
| Random walk, case 2 (out of         | 1.3 - 1.7         | 3164 / 4066       | -17 %       | +52 %       |
| distribution)                       |                   |                   |             |             |
+-------------------------------------+-------------------+-------------------+-------------+-------------+

Outdoor variables, calendar, setpoints and rain flags are identical in both environments.

************
Limitations
************

* The surrogate is accurate for policies similar to the ones in its training data (rule-based and
  trained agents), but not for arbitrary exploratory policies: with a random walk policy it
  underestimates overheating (about 1 C) and overestimates energy. Agents trained in the surrogate
  environment from scratch may exploit these errors; check them in the EnergyPlus environment.
* EnergyPlus also stops a circuit when the supply water is colder than the slab; this is not
  reproduced because the slab temperature is not part of the surrogate state.
* Only the Stockholm configuration and 30-minute timesteps are supported, and the episodes start
  on 2 October at the earliest.
* For this small building the surrogate environment is not faster than EnergyPlus: about 0.7 ms per
  step (7 s per episode, mostly network inference) versus 4-6 s per episode of EnergyPlus run time
  (plus its start-up).
