#!/usr/bin/env python3
from src.wqds.utils import load_config, set_seed
from src.wqds.data import prepare_dataset
from src.wqds.analysis import run_all

if __name__ == "__main__":
    cfg=load_config("config/config.yaml");set_seed(cfg["project"]["seed"])
    df,audit=prepare_dataset(cfg)
    print("Prepared rows:",len(df));print("Audit:",audit)
    print("Final metrics:",run_all(cfg))
