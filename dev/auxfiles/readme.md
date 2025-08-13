download the scotland-latest.osm.pbf from https://download.geofabrik.de/europe/united-kingdom/scotland.html

rm behaviour_planning_urban_planning_demor.sif
apptainer build behaviour_planning_urban_planning_demor.sif SingularityUrbanPlanningDemo.def
apptainer run --cleanenv --bind $(pwd)/sandbox-dump-default:/app/sandbox-dump-default behaviour_planning_urban_planning_demor.sif