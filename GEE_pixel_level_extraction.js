// ===============================
// PIXEL-LEVEL EXTRACTION VERSION
// KEY CHANGE: replaces reduceRegions(mean) with image.sample()
// Each pixel = one row → massive increase in training data
// 18 exports: 6 regions × 3 land cover classes
// ===============================


// -------------------------------
// 1. Load polygons
// -------------------------------
var regionCodes = ['1.2.11','1.2.12','1.2.13','1.2.14','1.2.15','1.2.16'];

var kistaj = ee.FeatureCollection('projects/ndvi-hungary/assets/kistaj90_eov');
var dtp = kistaj.filter(ee.Filter.inList('KISTAJ_KOD', regionCodes));
var studyGeom = dtp.geometry();


// -------------------------------
// 2. Land cover classes
// -------------------------------
var lc = ee.Image("ESA/WorldCover/v200/2021").select('Map');

var classes = [
  {name: 'Forest',    code: 10},
  {name: 'Grassland', code: 30},
  {name: 'Cropland',  code: 40}
];


// -------------------------------
// 3. MODIS 16-day NDVI with QA filtering
// -------------------------------
var modis = ee.ImageCollection('MODIS/061/MOD13Q1')
  .filterBounds(studyGeom)
  .filterDate('2010-01-01', '2025-12-31')
  .map(function(img) {
    var ndvi = img.select('NDVI').divide(10000);
    var qa   = img.select('SummaryQA');
    var mask = qa.eq(0).or(qa.eq(1));
    return ndvi
      .updateMask(mask)
      .rename('NDVI')
      .copyProperties(img, ['system:time_start'])
      .set('date', ee.Date(img.get('system:time_start')).format('YYYY-MM-dd'));
  });


// -------------------------------
// 4. Climate collections
// -------------------------------
var era5Daily = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR')
  .filterBounds(studyGeom)
  .select('temperature_2m');

var chirpsDaily = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
  .filterBounds(studyGeom)
  .select('precipitation');

var era5SM = ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
  .filterBounds(studyGeom)
  .select('volumetric_soil_water_layer_1');


// -------------------------------
// 5. Static bands — pixel-level spatial variability preserved
// (SoilGrids ~250 m, SRTM ~30 m → each pixel gets its own values)
// -------------------------------
var clay      = ee.Image("projects/soilgrids-isric/clay_mean").select('clay_0-5cm_mean').rename('clay');
var sand      = ee.Image("projects/soilgrids-isric/sand_mean").select('sand_0-5cm_mean').rename('sand');
var silt      = ee.Image("projects/soilgrids-isric/silt_mean").select('silt_0-5cm_mean').rename('silt');
var soc       = ee.Image("projects/soilgrids-isric/soc_mean").select('soc_0-5cm_mean').rename('soc');
var elevation = ee.Image("USGS/SRTMGL1_003").rename('elevation');

var staticBands = clay.addBands([sand, silt, soc, elevation]);


// -------------------------------
// 6. Add climate + static bands to every NDVI image
// (climate is spatially coarse but keeps the time dimension)
// -------------------------------
var addAllBands = function(img) {
  var start = ee.Date(img.get('system:time_start'));
  var end   = start.advance(16, 'day');

  var tColl  = era5Daily.filterDate(start, end);
  var pColl  = chirpsDaily.filterDate(start, end);
  var smColl = era5SM.filterDate(start, start.advance(1, 'day'));

  var t16 = ee.Image(ee.Algorithms.If(
    tColl.size().gt(0),
    tColl.mean().select(['temperature_2m'], ['tmean_16d']),
    ee.Image.constant(0).rename('tmean_16d')
  ));

  var p16 = ee.Image(ee.Algorithms.If(
    pColl.size().gt(0),
    pColl.sum().select(['precipitation'], ['ppt_16d']),
    ee.Image.constant(0).rename('ppt_16d')
  ));

  var sm = ee.Image(ee.Algorithms.If(
    smColl.size().gt(0),
    smColl.mean().select(['volumetric_soil_water_layer_1'], ['soil_moisture']),
    ee.Image.constant(0).rename('soil_moisture')
  ));

  return img
    .addBands([t16, p16, sm])
    .addBands(staticBands)
    .set('date', start.format('YYYY-MM-dd'));
};

var fullStack = modis.map(addAllBands);


// -------------------------------
// 7. Pixel-level export — one task per region × class (18 total)
//
// WHY sample() instead of reduceRegions(mean)?
//   • Each 250m pixel becomes its own row
//   • Preserves spatial variability of NDVI, soil, elevation
//   • Typical result: 100–500 pixels per class per region
//     → ~100–500× more rows than the mean approach
//
// NOTE: If a region is very large and exports exceed ~5M rows,
//       split by year (change filterDate in fullStack above).
// -------------------------------
regionCodes.forEach(function(code) {

  var region     = ee.Feature(dtp.filter(ee.Filter.eq('KISTAJ_KOD', code)).first());
  var regionGeom = region.geometry();
  var safeCode   = code.replace(/\./g, '_');

  classes.forEach(function(c) {
    var lcMask = lc.eq(c.code);

    // Map over every 16-day composite, sample all valid pixels
    var pixels = fullStack.map(function(img) {
      var date   = img.get('date');
      var masked = img.updateMask(lcMask);   // keep only this land-cover class

      // sample() returns one Feature per pixel — no averaging!
      var samples = masked.sample({
        region:     regionGeom,
        scale:      250,          // native MODIS resolution
        geometries: true,         // keep lat/lon for spatial analysis
        dropNulls:  true,         // skip masked / nodata pixels
        tileScale:  4             // helps with memory for large regions
      });

      // Attach metadata and pull coordinates into columns
      return samples.map(function(f) {
        var coords = f.geometry().coordinates();
        return f
          .set({
            'KISTAJ_KOD': code,
            'date':        date,
            'class':       c.name,
            'longitude':   coords.get(0),
            'latitude':    coords.get(1)
          })
          .setGeometry(null);   // drop geometry so CSV export is clean
      });

    }).flatten();

    Export.table.toDrive({
      collection:     pixels,
      description:    safeCode + '_' + c.name + '_pixels',
      fileNamePrefix: safeCode + '_' + c.name + '_pixels',
      fileFormat:     'CSV'
    });
  });
});


// -------------------------------
// 8. Quick visualisation (unchanged)
// -------------------------------
var july     = modis.filterDate('2025-07-01', '2025-07-31');
var lastJuly = ee.Image(july.sort('system:time_start', false).first());

var ndviVis = {
  min: -0.2, max: 0.9,
  palette: ['blue', 'white', 'lightgreen', 'green', 'darkgreen']
};

classes.forEach(function(c) {
  var maskedNdvi = lastJuly.updateMask(lc.eq(c.code)).clip(dtp);
  Map.addLayer(maskedNdvi, ndviVis, 'NDVI July 2025 – ' + c.name);
  print(ui.Chart.image.histogram(maskedNdvi, dtp, 250));
});
