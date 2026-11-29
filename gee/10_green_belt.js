// =====================================================================================
// 10_green_belt.js   (Google Earth Engine Code Editor)
// Third greening object: the Astana green belt (forest plantations around the city since 1997).
// Most of the belt was planted before Landsat 8, so this script uses Landsat 5 (1986-2011),
// Landsat 7 (1999-2012, only to bridge the gap before Landsat 8) and Landsat 8/9 (2013-2025).
//
// Idea. The belt has no open polygon, so it is found from the data:
//   belt pixel    = WorldCover 2021 tree cover (10), 5-40 km from the centre, whose summer NDVI rose
//                   against 1986-1996 (before the programme). Cohort by the period in which the rise
//                   was first seen:
//                     1 early : NDVI(1998-2003) - NDVI(1986-1996) >= 0.10
//                     2 mid   : not 1, NDVI(2007-2011) - NDVI(1986-1996) >= 0.10
//                     3 late  : not 1-2, NDVI(2019-2025) - NDVI(1986-1996) >= 0.15
//   control pixel = WorldCover grassland (30) or bare (60) in the same 5-40 km ring whose NDVI changed
//                   by less than 0.05 in every period against 1986-1996 (steppe that stayed steppe).
// For every acquisition (sensor + date) the mean LST and NDVI of each class are exported; in Python
// the difference belt minus control is taken within the acquisition, so the offset between sensors
// and the weather of the day cancel, as in the main analysis.
//
// TWO STEPS (the period medians over ~500 scenes are too heavy to recompute in every reduction):
//   STEP = 1 : builds the four NDVI period medians and the class raster and exports them as ONE
//              asset (ASSET_ID). Run, check the map layers, set START_EXPORT = true, Run, then RUN in
//              Tasks. Wait until the asset appears in the Assets tab (10-30 min).
//   STEP = 2 : reads the asset, drops patches smaller than MIN_PATCH_PX pixels, prints class sizes and three preview acquisitions, and with
//              START_EXPORT = true creates the four Drive exports.
//
// FIRST RUN WITH START_EXPORT = false: look at the console (number of acquisitions per sensor and
// year, class areas) and at the map layers. The years before 1997 decide whether the comparison
// "before the programme" is possible: Landsat 5 coverage of Kazakhstan in the late 1980s and 1990s
// can be thin. If 1986-1996 has fewer than about 5 clear acquisitions, tell me before exporting.
//
// Output (Google Drive, folder astana_uhi):
//   astana_green_belt_acq.csv          : acq_key, sensor, date, year, aoi_clear,
//                                        lst_<cls>, ndvi_<cls>, n_<cls> for cls in early, mid, late, ctrl
//   astana_green_belt_totals.csv       : class, n_total (pixels of 30 m), area_km2
//   astana_green_belt_classes.tif      : class raster, 30 m (1 early, 2 mid, 3 late, 9 control, 0 other)
//   astana_green_belt_ndvi_periods.tif : NDVI_P0..P3, median summer NDVI of the four periods
// Thermal band: Landsat 5 120 m, Landsat 7 60 m, Landsat 8/9 100 m, all delivered on a 30 m grid.
// =====================================================================================

// ============ COMMON SETTINGS (identical in all scripts, do not change) ============
var CRS = 'EPSG:32642';
var XMIN = 642000, XMAX = 702000, YMIN = 5634000, YMAX = 5706000;
var FOLDER = 'astana_uhi';
var AOI = ee.Geometry.Rectangle([XMIN, YMIN, XMAX, YMAX], CRS, false);
function grid(res) { return [res, 0, XMIN, 0, -res, YMAX]; }
// ==================================================================================

var STEP = 2;                          // 1: class asset, 2: tables and rasters to Drive
var START_EXPORT = true;
// Where to save the class asset. Same project root as ASSET_ID in 05_sample_points.js.
var ASSET_ID = 'projects/dataset-collection-511715/assets/astana_green_belt_v1';
var YEAR0 = 1986, YEAR1 = 2025;
var L7_YEARS = [1999, 2012];          // Landsat 7 only to bridge the years without Landsat 5 / 8
var MAX_SCENE_CLOUD = 60;             // scene metadata filter; the real filter is per class, in Python
var MIN_AOI_CLEAR = 0.2;              // share of clear pixels in the window
var PERIODS = {P0: [1986, 1996], P1: [1998, 2003], P2: [2007, 2011], P3: [2019, 2025]};
var D_EARLY = 0.10, D_LATE = 0.15, D_STABLE = 0.05;
var RING_KM = [5, 40];
var MIN_PATCH_PX = 25;                // STEP 2: drop patches smaller than this many 30 m pixels (8-connected).
                                      // 25 px = 2.25 ha, about one Landsat 5 thermal pixel (120 m); 1 = no filter
var CENTRE = ee.Geometry.Point([71.4305, 51.1283]);   // Bayterek, as in scripts/09_priority_map.py

// --- Landsat collections, June-August ---------------------------------------------------------
function coll(id, sensor, y0, y1, red, nir, st) {
  return ee.ImageCollection(id).filterBounds(AOI)
    .filter(ee.Filter.calendarRange(6, 8, 'month'))
    .filter(ee.Filter.calendarRange(y0, y1, 'year'))
    .filter(ee.Filter.lt('CLOUD_COVER', MAX_SCENE_CLOUD))
    .map(function (img) {
      var clear = img.select('QA_PIXEL').bitwiseAnd(0x3E).eq(0);   // dilated cloud, cirrus, cloud, shadow, snow
      var sr = img.select([red, nir]).multiply(0.0000275).add(-0.2);
      var ndvi = sr.normalizedDifference([nir, red]).rename('NDVI');
      ndvi = ndvi.updateMask(ndvi.abs().lte(1));
      var lst = img.select(st).multiply(0.00341802).add(149.0).subtract(273.15).rename('LST_C');
      var out = lst.addBands(ndvi).updateMask(clear.and(img.select(st).gt(0)));
      return ee.Image(out.copyProperties(img, ['system:time_start']))
                .set('sensor', sensor,
                     'acq_key', ee.String(sensor).cat('_').cat(img.get('DATE_ACQUIRED')),
                     'date', img.get('DATE_ACQUIRED'));
    });
}
var L5 = coll('LANDSAT/LT05/C02/T1_L2', 'L5', YEAR0, Math.min(YEAR1, 2011), 'SR_B3', 'SR_B4', 'ST_B6');
var L7 = coll('LANDSAT/LE07/C02/T1_L2', 'L7', L7_YEARS[0], L7_YEARS[1], 'SR_B3', 'SR_B4', 'ST_B6');
var L8 = coll('LANDSAT/LC08/C02/T1_L2', 'L8', 2013, YEAR1, 'SR_B4', 'SR_B5', 'ST_B10');
var L9 = coll('LANDSAT/LC09/C02/T1_L2', 'L9', 2021, YEAR1, 'SR_B4', 'SR_B5', 'ST_B10');
var ALL = L5.merge(L7).merge(L8).merge(L9);

// number of scenes per sensor and year (to check the years before 1997)
print('Scenes per sensor_year (after the metadata cloud filter):',
      ALL.map(function (i) {
        return i.set('sy', ee.String(i.get('sensor')).cat('_')
                     .cat(ee.Date(i.get('system:time_start')).format('YYYY')));
      }).aggregate_histogram('sy'));

var CLASSES = [{k: 1, name: 'early'}, {k: 2, name: 'mid'}, {k: 3, name: 'late'}, {k: 9, name: 'ctrl'}];
var PAL = {min: 1, max: 9, palette: ['006400', '2e8b57', '9acd32', 'ffffff', 'ffffff', 'ffffff', 'ffffff',
                                     'ffffff', 'd2b48c']};
var CLS_NAME = 'classes (dark green early, green mid, light green late, tan control)';
Map.centerObject(CENTRE, 10);

if (STEP === 1) {
  // --- NDVI of the four periods and the classes ------------------------------------------------
  var periodNdvi = function (p) {
    var y = PERIODS[p];
    return ALL.filter(ee.Filter.calendarRange(y[0], y[1], 'year')).select('NDVI').median().rename('NDVI_' + p);
  };
  Object.keys(PERIODS).forEach(function (p) {
    var y = PERIODS[p];
    print('Scenes in ' + p + ' (' + y[0] + '-' + y[1] + '):',
          ALL.filter(ee.Filter.calendarRange(y[0], y[1], 'year')).size());
  });
  var N0 = periodNdvi('P0'), N1 = periodNdvi('P1'), N2 = periodNdvi('P2'), N3 = periodNdvi('P3');
  var WC = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
  var DIST_KM = ee.FeatureCollection([ee.Feature(CENTRE)]).distance(RING_KM[1] * 1000 + 1000).divide(1000);
  var RING = DIST_KM.gte(RING_KM[0]).and(DIST_KM.lte(RING_KM[1]));
  var d1 = N1.subtract(N0), d2 = N2.subtract(N0), d3 = N3.subtract(N0);
  var tree = WC.eq(10).and(RING);
  var early = tree.and(d1.gte(D_EARLY));
  var mid = tree.and(early.not()).and(d2.gte(D_EARLY));
  var late = tree.and(early.not()).and(mid.not()).and(d3.gte(D_LATE));
  var ctrl = WC.eq(30).or(WC.eq(60)).and(RING)
    .and(d1.abs().lt(D_STABLE)).and(d2.abs().lt(D_STABLE)).and(d3.abs().lt(D_STABLE));
  var CLS = ee.Image(0).where(early, 1).where(mid, 2).where(late, 3).where(ctrl, 9)
    .unmask(0).rename('cls').toFloat();
  var OUT = N0.addBands(N1).addBands(N2).addBands(N3).toFloat().addBands(CLS);

  Map.addLayer(N0, {min: 0, max: 0.6, palette: ['brown', 'yellow', 'green']}, 'NDVI 1986-1996', false);
  Map.addLayer(N3, {min: 0, max: 0.6, palette: ['brown', 'yellow', 'green']}, 'NDVI 2019-2025', false);
  Map.addLayer(CLS.selfMask(), PAL, CLS_NAME);
  Map.addLayer(CENTRE.buffer(RING_KM[0] * 1000), {color: 'red'}, 'inner ring limit', false);
  print('STEP 1: look at the map (zoom in: tiles are computed on the fly). Class sizes are printed in STEP 2.');

  if (START_EXPORT) {
    Export.image.toAsset({image: OUT, description: 'astana_green_belt_v1_asset', assetId: ASSET_ID,
                          crs: CRS, crsTransform: grid(30), region: AOI, maxPixels: 1e9});
    print('Export created: Tasks -> RUN. Then set STEP = 2.');
  }
}

if (STEP === 2) {
  var IMG = ee.Image(ASSET_ID);
  var RAW_CLS = IMG.select('cls').toUint8();
  // keep only patches of at least MIN_PATCH_PX pixels of the same class
  var CLS2 = ee.Image(0).toUint8().rename('cls');
  CLASSES.forEach(function (c) {
    var m = RAW_CLS.eq(c.k).selfMask();
    var big = m.connectedPixelCount(MIN_PATCH_PX + 1, true).gte(MIN_PATCH_PX);
    CLS2 = CLS2.where(big.unmask(0), c.k);
  });
  CLS2 = CLS2.reproject({crs: CRS, crsTransform: grid(30)});
  Map.addLayer(RAW_CLS.selfMask(), PAL, 'classes before the patch filter', false);
  Map.addLayer(CLS2.selfMask(), PAL, CLS_NAME);

  // class sizes
  var areaFc = ee.FeatureCollection(CLASSES.map(function (c) {
    var n = CLS2.eq(c.k).selfMask().reduceRegion({reducer: ee.Reducer.count(), geometry: AOI, crs: CRS,
                                                  crsTransform: grid(30), maxPixels: 1e9}).get('cls');
    return ee.Feature(null, {'class': c.name, n_total: n, area_km2: ee.Number(n).multiply(900).divide(1e6)});
  }));
  print('Class sizes (30 m pixels, km2):', areaFc);

  // --- acquisitions: mosaic by sensor + date, class means -------------------------------------
  var reducer = ee.Reducer.mean().combine(ee.Reducer.count(), null, true);
  var oneAcq = function (key) {
    var imgs = ALL.filter(ee.Filter.eq('acq_key', key));
    var first = ee.Image(imgs.first());
    var img = imgs.mosaic();
    var okFrac = img.select('LST_C').mask().unmask(0).rename('ok')
      .reduceRegion({reducer: ee.Reducer.mean(), geometry: AOI, crs: CRS, crsTransform: grid(120),
                     maxPixels: 1e8}).get('ok');
    var f = ee.Feature(null, {acq_key: key, sensor: first.get('sensor'), date: first.get('date'),
                              year: ee.Number.parse(ee.String(first.get('date')).slice(0, 4)),
                              aoi_clear: okFrac});
    CLASSES.forEach(function (c) {
      var r = img.updateMask(CLS2.eq(c.k)).reduceRegion({reducer: reducer, geometry: AOI, crs: CRS,
                                                         crsTransform: grid(30), maxPixels: 1e9, tileScale: 4});
      f = f.set('lst_' + c.name, r.get('LST_C_mean'), 'ndvi_' + c.name, r.get('NDVI_mean'),
                'n_' + c.name, r.get('LST_C_count'));
    });
    return f;
  };
  var KEYS = ALL.aggregate_array('acq_key').distinct().sort();
  print('Acquisitions in total:', KEYS.size());
  // preview: three acquisitions from different sensors only (all of them only in the batch export)
  var PREVIEW = ee.List(['L5', 'L7', 'L8']).map(function (sn) {
    return KEYS.filter(ee.Filter.stringStartsWith('item', sn)).get(5);
  });
  print('Preview, three acquisitions (check the columns and that lst_* are not empty):',
        ee.FeatureCollection(PREVIEW.map(oneAcq)));

  if (START_EXPORT) {
    var KEPT = ee.FeatureCollection(KEYS.map(oneAcq)).filter(ee.Filter.gte('aoi_clear', MIN_AOI_CLEAR));
    var cols = ['acq_key', 'sensor', 'date', 'year', 'aoi_clear'];
    CLASSES.forEach(function (c) { cols.push('lst_' + c.name, 'ndvi_' + c.name, 'n_' + c.name); });
    Export.table.toDrive({collection: KEPT, description: 'astana_green_belt_acq', folder: FOLDER,
                          fileFormat: 'CSV', selectors: cols});
    Export.table.toDrive({collection: areaFc, description: 'astana_green_belt_totals', folder: FOLDER,
                          fileFormat: 'CSV', selectors: ['class', 'n_total', 'area_km2']});
    Export.image.toDrive({image: CLS2, description: 'astana_green_belt_classes', folder: FOLDER,
                          crs: CRS, crsTransform: grid(30), region: AOI, maxPixels: 1e9});
    Export.image.toDrive({image: IMG.select(['NDVI_P0', 'NDVI_P1', 'NDVI_P2', 'NDVI_P3']),
                          description: 'astana_green_belt_ndvi_periods', folder: FOLDER,
                          crs: CRS, crsTransform: grid(30), region: AOI, maxPixels: 1e9});
    print('Exports created: open the Tasks tab and press RUN on each of the four.');
  }
}