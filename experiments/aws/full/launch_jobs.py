"""Launch snippets for the 7k-song build + training jobs. NOT run locally: paste the body into the AWS MCP run_script tool (it provides call_boto3).
Set WHAT = "build" | "train" and edit RUNS. All training runs use the same stack (G7 + torch 2.9.0 image), one process per GPU."""
ACCOUNT = "<your-aws-account-id>"   # fill in before pasting
B = f"chartgen-train-{ACCOUNT}-usw2"; R = "us-west-2"
ROLE = f"arn:aws:iam::{ACCOUNT}:role/chartgen-sagemaker"
IMG = "763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker"
ENTRY = "mkdir -p /opt/work && tar xzf /opt/ml/input/data/code/code.tar.gz -C /opt/work && cd /opt/work && python -u entry_full.py"
PROC = ["b1", "s01", "s02b", "s03", "04-0621", "05-0628", "06-0638", "07-0657", "08-0657", "09-0708", "10-0737"]   # runs/chartgen-proc-<x>/proc/shard_XX_out.tar
def ch(name, prefix): return {"ChannelName": name, "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": f"s3://{B}/{prefix}", "S3DataDistributionType": "FullyReplicated"}}, "InputMode": "File"}
def job(name, itype, channels, env, hours=6, vol=300):
    return {"TrainingJobName": name, "RoleArn": ROLE, "AlgorithmSpecification": {"TrainingImage": IMG, "TrainingInputMode": "File", "ContainerEntrypoint": ["bash", "-c", ENTRY]},
            "InputDataConfig": channels, "OutputDataConfig": {"S3OutputPath": f"s3://{B}/out/"}, "CheckpointConfig": {"S3Uri": f"s3://{B}/runs/{name}/", "LocalPath": "/opt/ml/checkpoints"},
            "ResourceConfig": {"InstanceType": itype, "InstanceCount": 1, "VolumeSizeInGB": vol}, "StoppingCondition": {"MaxRuntimeInSeconds": int(hours * 3600)}, "Environment": env}
BUILD = job("chartgen-build7k-a", "ml.g7.4xlarge", [ch("code", "code/f1/"), ch("old", "full/old/")] + [ch("p" + p.replace("-", ""), f"runs/chartgen-proc-{p}/proc/") for p in PROC],
            {"MODE": "build", "CACHE_BUCKET": B, "CACHE_PREFIX": "full/cache7k", "BUILD_ARGS": "--val200 200 --tune60 60 --seed 0 --threads 8"}, hours=3)
STEPS = 150000
def targs(name, init, w, extra=""): return f"--cache {{DATA}}/cache --out {{OUT}}/run --name {name} --init {init} --w {w} --steps {STEPS} --amp --evaldir {{DATA}}/eval {extra}".strip()
TRAIN_CH = [ch("code", "code/f1/"), ch("cache", "full/cache7k/"), ch("eval", "data/eval/")]
TRAIN = [job("chartgen-full-a", "ml.g7.4xlarge", TRAIN_CH, {"MODE": "train", "TRAIN_ARGS": targs("w4_widen", "widen-adtof", 4) + " ;; " + targs("w1_adtof_old", "adtof", 1, "--origin old")}, hours=8),
         job("chartgen-full-b", "ml.g7.2xlarge", TRAIN_CH, {"MODE": "train", "TRAIN_ARGS": targs("w1_adtof", "adtof", 1) + " ;; " + targs("w4_scratch", "scratch", 4)}, hours=8)]
# out = [await call_boto3(service_name="sagemaker", operation_name="CreateTrainingJob", region_name=R, params=j) for j in ([BUILD] if WHAT == "build" else TRAIN)]
