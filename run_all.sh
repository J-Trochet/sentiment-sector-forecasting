#!/bin/bash
# Runs the notebooks in order and stops at the first error. Start it from the project folder:
#     bash run_all.sh          every notebook
#     bash run_all.sh quick    without the two slow ones that train the LSTM (11 and 12),
#                              whose saved results are used instead
# RUN_FINAL_TEST is True in the final test notebook. False rehearses on 2013 to 2018 and saves nothing.
cd "$(dirname "$0")/code" || exit 1
for notebook in 0*.ipynb 1*.ipynb; do
    if [ "$1" = "quick" ] && [[ "$notebook" == 11_* || "$notebook" == 12_* ]]; then
        echo "Skipping $notebook"
        continue
    fi
    echo "Running $notebook"
    python -m nbconvert --to notebook --execute --inplace "$notebook" --log-level ERROR || exit 1
done
echo "All notebooks ran without errors"
