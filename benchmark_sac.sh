#!/bin/bash

#SBATCH --account=csmpi
#SBATCH --partition=csmpi_fpga_long
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:0
#SBATCH --time=1:00:00
#SBATCH --output=results/slurm/eloc-%j.out
#SBATCH --error=results/slurm/eloc-%j.err

PYTHON_EXEC="python3"

# Experiment variables:
SEED=0
GAMMA=0.5
TC=32
WARMUP_RUNS=3
RUNS=7
MODE="batched"

mkdir tmp
cp runs.txt tmp/runs.txt
touch results/sac_mt$TC.csv
echo "alpha,L,nspins,nhidden,nsamples,mode,run_index,warmup_runs,measured_runs,runtime_ms" > results/sac_mt$TC.csv

NR_EXPERIMENTS=`awk 'END{print FNR}' tmp/runs.txt`

# Generate state and RBM:
i=1
while [ $i -le $NR_EXPERIMENTS ]; do
  echo "Generating state and RBM for experiment $i/$NR_EXPERIMENTS"
  args=`awk "NR==$i" tmp/runs.txt`
  ALPHA=${args[0]}
  L=${args[1]}
  NSAMPLES=${args[2]}
  $PYTHON_EXEC auxiliary/generate_states.py $ALPHA $L $NSAMPLES $SEED
  $PYTHON_EXEC auxiliary/generate_RBM.py $ALPHA $L $NSAMPLES $SEED
  ((i++))
done

echo "Compiling multi-threaded eloc.sac"
sac2c -mt_bind numa -tmt_pth eloc.sac -o tmp/sac_mt.batched

# Running experiments:
i=1
while [ $i -le $NR_EXPERIMENTS ]; do
  args=($(awk "NR==$i" tmp/runs.txt | tr -d "\n\r"))
  echo "Running warmup experiment $args ($i/$NR_EXPERIMENTS)"

  j=1
  while [ $j -le $WARMUP_RUNS ]; do
    MS=`./tmp/sac_mt.batched $args -mt $TC -id $TC`
    echo "($j/$WARMUP_RUNS): $MS"
    ((j++))
  done

  echo "Running experiment $args ($i/$NR_EXPERIMENTS)"
  j=1
  while [ $j -le $RUNS ]; do
    ALPHA=${args[0]}
    L=${args[1]}
    NSAMPLES=${args[2]}
    NSPINS=$((L*L))
    NHIDDEN=$((ALPHA*NSPINS))
    RET=($(./tmp/sac_mt.batched $ALPHA $L $NSAMPLES $GAMMA -mt $TC -id $TC))
    echo "($j/$RUNS): $RET"
    echo "$ALPHA,$L,$NSPINS,$NHIDDEN,$NSAMPLES,$MODE,$j,$WARMUP_RUNS,$RUNS,$RET" >> results/sac_mt$TC.csv
    ((j++))
  done
  ((i++))
done
