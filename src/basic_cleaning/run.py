#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(args)

    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact.
    logger.info("Downloading input artifact %s", args.input_artifact)
    artifact_local_path = run.use_artifact(args.input_artifact).file()
    df = pd.read_csv(artifact_local_path)
    logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])

    # Drop price outliers (inclusive range agreed with the stakeholders)
    idx = df["price"].between(args.min_price, args.max_price)
    df = df[idx].copy()
    logger.info(
        "Kept %d rows with %.1f <= price <= %.1f (dropped %d outliers)",
        df.shape[0], args.min_price, args.max_price, (~idx).sum(),
    )

    # Convert last_review from string to datetime. Missing values are kept;
    # they are imputed later by the inference pipeline.
    df["last_review"] = pd.to_datetime(df["last_review"])
    logger.info("Converted last_review to datetime")

    df.to_csv("clean_sample.csv", index=False)
    logger.info("Saved clean_sample.csv")

    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file("clean_sample.csv")
    run.log_artifact(artifact)
    logger.info("Uploaded %s to W&B as type %s", args.output_artifact, args.output_type)

    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Fully-qualified name of the raw input artifact, e.g. sample.csv:latest",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned output artifact, e.g. clean_sample.csv",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output artifact, e.g. clean_sample",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the output artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum nightly price to keep (inclusive)",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum nightly price to keep (inclusive)",
        required=True,
    )

    args = parser.parse_args()
    go(args)
