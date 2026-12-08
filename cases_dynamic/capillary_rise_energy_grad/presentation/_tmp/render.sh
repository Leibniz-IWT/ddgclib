#!/usr/bin/env bash
# temporary: rebuild deck 2 and render it to PNG in _tmp/<name>
set -e
name=${1:-r}
here=/home/endres/projects/ddgclib/cases_dynamic/capillary_rise_energy_grad/presentation
py=/home/endres/anaconda3/envs/ddg/bin/python
cd /home/endres/projects/ddgclib
if [ "$2" = "media" ]; then $py $here/make_deck2_media.py | tail -2; fi
$py $here/build_deck2.py | tail -1
mkdir -p $here/_tmp/$name
cp $here/mesh_independent_contact_line.pptx $here/_tmp/$name/d2.pptx
cd $here/_tmp/$name
soffice --headless -env:UserInstallation=file://$here/_tmp/lo_profile --convert-to pdf d2.pptx >/dev/null 2>&1
pdftoppm -r 110 -png d2.pdf s >/dev/null 2>&1
ls | tr '\n' ' '
