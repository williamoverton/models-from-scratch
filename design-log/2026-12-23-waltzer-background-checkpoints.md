# Publish one remote checkpoint in the background

Keep the [interruptible training recovery rule](2026-12-22-waltzer-finalists-and-interruptible-training.md): only a complete R2 generation is durable. Let the GPU continue after an atomic local save instead of waiting about 2½ minutes for the network.

Pin the saved files with hard links. Mark that step on the ordered SSH channel so the controller freezes its SQLite history before processing any newer metrics. Hash and upload from the pinned files. Never change the R2 pointer until the matching files and history have been verified and stored.

Limit each worker to one publication at a time. The next publication and Stop wait for it. A failure stops training rather than letting an unrecoverable run continue. While an upload is in flight, the dashboard can be more than one publication interval ahead of the latest recovery point. Allow for both an outstanding and a final upload within the existing lease deadline.
