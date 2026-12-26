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

    # Drop price outliers
    idx = df["price"].between(args.min_price, args.max_price)
    logger.info(
        "Dropping %d of %d rows with price outside [%s, %s]",
        (~idx).sum(), len(df), args.min_price, args.max_price,
    )
    df = df[idx].copy()

    # Convert last_review from text to datetime (missing values are kept)
    logger.info("Converting last_review to datetime")
    df["last_review"] = pd.to_datetime(df["last_review"])

    # Drop listings located outside the NYC boundaries
    idx = df["longitude"].between(-74.25, -73.50) & df["latitude"].between(40.5, 41.2)
    logger.info("Dropping %d rows located outside the NYC boundaries", (~idx).sum())
    df = df[idx].copy()

    # Save without the index, which would otherwise become an extra column
    df.to_csv("clean_sample.csv", index=False)

    logger.info("Uploading %s with %d rows", args.output_artifact, len(df))
    artifact = wandb.Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file("clean_sample.csv")
    run.log_artifact(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name and version of the raw data artifact to clean, e.g. sample.csv:latest",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned data artifact to create",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output artifact",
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
