# Clean surface validation plan

The current release cannot perform automatic PASS or FAIL decisions. Keep manual inspection in place.

1. Obtain permission to use images from the intended production environment. Ask quality inspectors to label verified clean material and defect types. Retain disputed cases separately. Include reflections, scale, dust and changes of lighting.
2. Store local files in data/raw/factory/ with a CSV manifest containing image, lot, camera, acquisition_time, verified_label and reviewer. Use clean only for verified negatives. Keep images of the same lot and adjacent frames together. Do not populate this set with unverified NEU-DET examples.
3. Use new train, validation and blind test production lots. Train a clean-versus-defect model or validated reject option, and include genuine negative images for detector training. Keep the existing six-class benchmark separate.
4. Agree acceptable false acceptance and false rejection rates with the line owner before choosing a threshold. Report uncertainty by production lot, class and lighting condition. Route uncertain, missing and out-of-distribution inputs to manual review.
5. Test the whole acquisition path at the intended speed in shadow mode. Release automated disposition only after sign-off. Keep a rollback checkpoint and periodic drift checks.
