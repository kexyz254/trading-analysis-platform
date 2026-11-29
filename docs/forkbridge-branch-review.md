# Reviewing branch updates with ForkBridge

Use **Actions → ForkBridge Branch Review → Run workflow** from `main`. Select a branch in this repository to compare against the exact `main` commit at the time of dispatch. The retained `master` branch is the default comparison. Changes to the workflow or its policy on `main` also review the retained branch.

The policy comes from the selected `main` commit at [`.github/forkbridge-policy.json`](../.github/forkbridge-policy.json). It checks the Python dependencies, the CI installation step, the Dockerfile, and the Docker build workflow. Changes to what the repository should protect go through ordinary policy review.

Read the job summary for the decision, commit IDs, and next step. Download the `forkbridge-report` artifact for machine-readable evidence.

| Verdict | Response |
| --- | --- |
| `verified` | The selected requirements passed. Continue normal code review and CI. |
| `regression` | Review the failed contract and decide whether the candidate or the policy needs a reviewed change. |
| `conflict` | Resolve the conflict on a review branch. Keep the fork commit as the first parent and the candidate as the second. |
| `inconclusive` | Review missing evidence or a baseline mismatch. A resolution with stale parents requires a new comparison. |

To recheck a resolution, push the reviewed merge commit to a separate branch through normal Git and rerun the workflow with both the original candidate branch and the resolution branch. If either compared branch has advanced, update the resolution for the current commits.

The review has read-only repository access, requires no trading credentials, and performs no deployments. The check is scoped to the committed requirements above.
