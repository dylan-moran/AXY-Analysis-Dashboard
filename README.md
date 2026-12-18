# AXY-Analysis-Dashboard
Streamlit dashboard for processing raw AXY biologging data from shark+ray borne finclamps or stomach tags 

In your main directory make architecture look like this:

Main/
   app.py
   requirements.txt
   ---src/
         app_helpers.py
         config.py
         dead_reckoning.py
         event.py
         io.py
         metrics.py
         plotting.py
   ---pages/
      --- 01-07 py files
   ---img/
         Right_arrow.png
         Shark_Orientation.png
         AXY_orientation.png
   ---data/
         raw/
            [csvs from ard conversion files here]
