from enum import Enum


class QEMetricType(str, Enum):
    COMET_KIWI = "cometkiwi"
    METRICX_24 = "metricx24"