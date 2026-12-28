"""
Refit every image of a run with pythermometry, using the trap frequencies of
each shot's ODT2 value. Nothing is written into the raw run folder.

Needs the 'thermometry' conda environment (numba); heating_vs_trapfreq.py calls
this as a subprocess. To run by hand:

    python refit_T.py RUN_DIR OUT_CSV "{\"1.0\": [71, 408, 400], ...}"

Pass {} to keep the run's own trap frequencies (to check against the original).
"""
import json
import os
import shutil
import sys

PYTHERMOMETRY = r'D:\LocalCode\pythermometry'


def main(run_dir, out_csv, freqs_json):
    freqs = {round(float(k), 2): v for k, v in json.loads(freqs_json).items()}
    run_dir, out_csv = os.path.normpath(run_dir), os.path.abspath(out_csv)
    out_dir = os.path.dirname(out_csv)
    os.makedirs(out_dir, exist_ok=True)

    sys.path.insert(0, PYTHERMOMETRY)
    os.chdir(PYTHERMOMETRY)
    import matplotlib
    matplotlib.use('Agg')
    import settings
    from analysis_runner import run_analysis

    s = settings.settings(run_dir)
    # pythermometry normally writes into the run folder: redirect all of it
    s.save = lambda: None
    s.file_metadata['outfile'] = out_csv
    s.file_metadata['plot_path'] = os.path.join(out_dir, 'plots', '*')
    bad_shots = os.path.join(out_dir, 'ec_bad_shots.txt')
    shutil.copyfile(s.eigenclean_cfg['bad_shots_fpath'], bad_shots)
    s.eigenclean_cfg['bad_shots_fpath'] = bad_shots
    s.ec_badshots = settings.badShots(bad_shots)
    s.img_eval_cfg['refit_all'] = True

    def freqs_for_shot(i, df):
        f = freqs[round(float(df.loc[i, 'odt2']), 2)]
        df.loc[i, ['trap_fx', 'trap_fy', 'trap_fz']] = f
        return f

    def progress(stage, done=None, total=None):
        print(stage if done is None else f'[{done + 1}/{total}] {stage}',
              flush=True)

    run_analysis(s, {'talk': 0}, progress=progress,
                 trap_freqs_fn=freqs_for_shot if freqs else None)


if __name__ == '__main__':
    main(*sys.argv[1:4])
