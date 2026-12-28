# Data

`uber_zones_2015.csv`: Uber pickups in New York City per day (rows) and taxi zone (columns), 1 January to 30 June 2015.
Counted from the trip records in [fivethirtyeight/uber-tlc-foil-response](https://github.com/fivethirtyeight/uber-tlc-foil-response),
keeping the 101 zones with a median of at least 100 pickups a day. FiveThirtyEight got the records from the NYC Taxi &
Limousine Commission and shares its data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`uber_cells_2014.csv`: the same for 1 April to 30 September 2014, from the same source. Those records have coordinates
instead of zones, so each column is a square of 0.01 degrees, about 1 km (`4075_7399` is around 40.75, -73.99). It keeps
the squares with a median of at least 50 pickups a day and none at zero.
