from .GenderDataset import GenderDataset


class GenderUnambiguousDataset(GenderDataset):

    # The source states the gender (female / male), so one translation is the correct one
    required_columns = GenderDataset.required_columns + ["source_gender"]
