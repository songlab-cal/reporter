"""The shared training clock counts IID draws, including repeated examples."""

SHARED_SCHEDULE_KEYS = {
    "effective_batch_size",
    "validation_every_examples",
    "max_examples",
}


def validate_schedule(recipe):
    for key in (*sorted(SHARED_SCHEDULE_KEYS), "batch_size", "early_stopping_patience"):
        value = recipe.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    effective = recipe["effective_batch_size"]
    interval = recipe["validation_every_examples"]
    if effective != 64:
        raise ValueError("The standardized effective_batch_size must be 64")
    if effective % recipe["batch_size"]:
        raise ValueError("batch_size must divide effective_batch_size")
    accumulation = effective // recipe["batch_size"]
    if recipe.get("grad_accum", accumulation) != accumulation:
        raise ValueError("batch_size * grad_accum must equal effective_batch_size")
    if interval % effective:
        raise ValueError("validation_every_examples must be a multiple of effective_batch_size")
    if recipe["max_examples"] % interval:
        raise ValueError("max_examples must be a multiple of validation_every_examples")
    if "epochs" in recipe:
        raise ValueError("epochs is obsolete; set max_examples and validation_every_examples")
    return accumulation
