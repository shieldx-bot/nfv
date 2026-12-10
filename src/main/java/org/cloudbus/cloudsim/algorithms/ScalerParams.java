package org.cloudbus.cloudsim.algorithms;

import com.fasterxml.jackson.annotation.JsonProperty;

public class ScalerParams {
    @JsonProperty("feature_range_min")
    public double featureRangeMin;

    @JsonProperty("feature_range_max")
    public double featureRangeMax;

    @JsonProperty("data_min_")
    public double[] dataMin;

    @JsonProperty("data_max_")
    public double[] dataMax;

    @JsonProperty("data_range_")
    public double[] dataRange;

    @JsonProperty("scale_")
    public double[] scale;

    @JsonProperty("min_")
    public double[] min;

    @JsonProperty("input_length")
    public int inputLength;

    @JsonProperty("output_length")
    public int outputLength;
}