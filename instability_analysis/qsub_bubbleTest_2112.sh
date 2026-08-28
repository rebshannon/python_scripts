#!/bin/bash -l

#$ -m bea 
#$ -j y
#$ -N getInterface
#$ -l h_rt=60:00:00
#MPI_BUFFER_SIZE = 8192
#$ -P aeracous

#  Any number <= 28:
#$ -pe omp 1

# Load modules
#module load python3
module load miniconda
conda activate work-env
export PYTHONPATH='/projectnb/aeracous/REBECCA/Silo-main/install/lib64:'${PYTHONPATH}

cd $AHOME/python_scripts/instability_analysis

#pip install -e .
#echo 'installed, running code now...'
#echo 'conda prefix is'$CONDA_PREFIX
python run_extract_interface.py


echo "B2"
sed -i 's/U267_D2_B1/U267_D2_B2/g' run_extract_interface.py
python run_extract_interface.py

echo "B3"
sed -i 's/U267_D2_B2/U267_D2_B3/g' run_extract_interface.py
python run_extract_interface.py

echo "B2b"
sed -i 's/U267_D2_B3/U267_D2_B2b/g' run_extract_interface.py
python run_extract_interface.py

echo "B4"
sed -i 's/U267_D2_B2b/U267_D2_B4/g' run_extract_interface.py
python run_extract_interface.py

echo "B2"
sed -i 's/U267_D2_B4/U267_D2_B2/g' run_extract_interface.py
pythong run_extract_interface.py


echo 'after python code here'
