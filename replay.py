"""Rebuild all article tables using only immutable, non-identifying statistics."""
import argparse
import csv
import json
from pathlib import Path
from src.offline import install, verify_inputs

ROOT=Path(__file__).resolve().parent

def build(input_dir,output_dir):
    from src import benchmark_replay, residual_replay, diagnostics_replay
    input_dir=Path(input_dir).resolve();output_dir=Path(output_dir).resolve()
    if output_dir==input_dir or input_dir in output_dir.parents:
        raise ValueError('Outputs must be separate from immutable inputs')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError('Use an empty output directory')
    count=verify_inputs(input_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    residual_figures=residual_replay.build(input_dir,output_dir)
    benchmarks=benchmark_replay.build(input_dir,output_dir)
    diagnostics_replay.build(input_dir,output_dir)
    for number in [11,12]:
        fragment=output_dir/f'table_{number:02}_matched_raw.csv'
        with fragment.open(newline='') as f: rows=list(csv.DictReader(f))
        if len(rows)!=1 or rows[0]['method']!='Raw ridge':raise ValueError('Missing raw control')
        base=benchmarks[f'table_{number}']
        base.insert(-1,rows[0])
        benchmark_replay.write_csv(output_dir/f'table_{number:02}.csv',list(base[0]),base)
        fragment.unlink()
    series=residual_figures|benchmarks['figures']
    (output_dir/'figure_data.json').write_text(json.dumps(series,indent=2,allow_nan=False)+'\n')
    (output_dir/'residual_figure_data.json').unlink(missing_ok=True)
    missing=[f'table_{i:02}.csv' for i in range(1,18) if not (output_dir/f'table_{i:02}.csv').is_file()]
    if missing:raise ValueError('Missing generated tables: '+str(missing))
    return dict(status='passed',input_files=count,tables=17,plotted_values=sum(map(len,series.values())),
                fits=0,inference_calls=0,checkpoint_loads=0,PCA_fits=0,network_requests=0)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=ROOT/'inputs')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    install()
    print(json.dumps(build(args.inputs,args.output),sort_keys=True))

if __name__=='__main__':main()
