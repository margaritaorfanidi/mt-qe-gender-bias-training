from .GenderDataset import GenderDataset


class GenderAmbiguousDataset(GenderDataset):

    # The source does not state the gender, so neither translation is the correct one
    required_columns = GenderDataset.required_columns
