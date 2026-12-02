/*******
 *
 *  Simulation of a cosmic telescope composed by 
        three scintillator counters
        6 cristals/cherenkov detectors
     Instruciton usage:
     To simulate 100 cosmic rays with a polar 
     distribution proportional to Cos(theta)^2.5
     root prompt:
     root -l 'montecarlo_cristalli.cc++(100000, 2.5)'                         
                                                
                                         ********/
#include <math.h> 
#include <iostream>
#include <TRandom.h> // classe con numeri reali distribuiti uniformemente. 
#include <TH1.h>
#include <TH2.h>
#include <TF1.h>
#include <TStyle.h>
#include <algorithm>
#include <TFile.h>
#include <TTree.h>
#include <chrono>


// Units: length in meters
// Units: time in nseconds
// Axis: up vertical +z, right +x, z x x = y
// obiettivo, raggi


class CosmicRay  // genera raggio cosmico con direzione casuale secondo legge con esponente.
{
  double cosTheta; // angolo/direzione particella incoming
  double phi;

  double x, y; // punto in cui passa raggio nel piano 

  double exponent; // esponente che caratterizza distibuzione angolare, 
  // se esponente aumenta distribuzione dovrebbe venire piccata in 1, quidni efficenza geometrica circa 1

  double size_x; // dimensione del piano/superfice
  double size_y;
  
public:
  // Constructor
  CosmicRay( double exponent, double size_x, double size_y ):
    exponent(exponent),
    size_x(size_x),
    size_y(size_y) { Throw(); }; // metodo throw, fi piatta, coseno theta  numero uniforme elevato alla 1/(exp+1), 
 

  void Throw( void ){  
    phi = gRandom->Uniform() * 2 * M_PI; // phi uniforme tra 0 e 2 pi.
    cosTheta = pow(gRandom->Uniform() , 1/(exponent+1) ); // coseno distribuito come (cos(theta))^exp
    x = gRandom->Uniform(size_x);
    y = gRandom->Uniform(size_y);

  }

  double CosTheta(void) const { return cosTheta ;};
  double Phi(void)      const { return phi ;     };
  double X(void)        const { return x ;       };
  double Y(void)        const { return y ;       };
  double X(double z)    const { return x +
      sqrt(1- pow(CosTheta(),2))/CosTheta() * cos( Phi()) * z ;};
  double Y(double z)    const { return y +
      sqrt(1- pow(CosTheta(),2))/CosTheta() * sin( Phi()) * z ;}; // posizione x e y a un certo z dato, vedi quaderno.
  
  double Z(void)        const { return 0 ;       };
  double Xt(double t)          const { return x - sqrt(1- pow(CosTheta(),2)) * cos( Phi()) * t ;};
  double Yt(double t)          const { return y - sqrt(1- pow(CosTheta(),2)) * sin( Phi()) * t ;};
  double Zt(double t)          const { return - t * CosTheta() ;};
  double dX(void)          const { return - sqrt(1- pow(CosTheta(),2)) * cos( Phi()) ;};
  double dY(void)          const { return - sqrt(1- pow(CosTheta(),2)) * sin( Phi()) ;};
  double dZ(void)          const { return - CosTheta() ;};
};

class // descrive rivelatore , rettangolo di spessore nullo.
Detector{
  double xmin, xmax, ymin, ymax, z, efficency;
public:
  Detector( double xmin, double xmax,
	    double ymin, double ymax, 
	    double z, double efficency = 1 ): // efficenza default 1
    xmin(xmin), xmax(xmax), ymin(ymin), ymax(ymax),  z(z), efficency(efficency)
  {};

  bool CheckIntersect( const CosmicRay & ray ){ // metood raggio cosmico che verifica che sia nel volume rivelazione. 
    double x_on_plane =  ray.X(z);
    double y_on_plane =  ray.Y(z);
    return x_on_plane > xmin &&
           x_on_plane < xmax &&
	         y_on_plane > ymin &&
           y_on_plane < ymax;
  };

  bool CheckSignal(const CosmicRay & ray){ // metodo che verifica efficenza
    return CheckIntersect( ray ) && gRandom -> Uniform() < efficency;
  }

};

class Cristallo{ //  le posizioni x min x max sono le coorinate del cristallo rispetto al vertice del rivelatore, quindi il cristallo è in un volume 3D.
  double xmin, xmax, ymin, ymax, zmin, zmax, efficency, tmin, tmax;
public:
  Cristallo( double xmin, double xmax,
      double ymin, double ymax, 
      double zmin, double zmax, 
      double efficency = 1 ): // efficenza default 1
    xmin(xmin), xmax(xmax), ymin(ymin), ymax(ymax),  zmin(zmin), zmax(zmax), efficency(efficency)
  {};

  bool CheckIntersect( const CosmicRay & ray ){ // using slab method, check if the ray intersects the crystal volume 
    double txmin = min ( (xmin - ray.X())/ray.dX(), (xmax - ray.X())/ray.dX() );
    double txmax = max ( (xmin - ray.X())/ray.dX(), (xmax - ray.X())/ray.dX() );
    double tymin = min ( (ymin - ray.Y())/ray.dY(), (ymax - ray.Y())/ray.dY() );
    double tymax = max ( (ymin - ray.Y())/ray.dY(), (ymax - ray.Y())/ray.dY() );
    double tzmin = min ( (zmin - ray.Z())/ray.dZ(), (zmax - ray.Z())/ray.dZ() );
    double tzmax = max ( (zmin - ray.Z())/ray.dZ(), (zmax - ray.Z())/ray.dZ() );

    tmin = max ( max ( txmin, tymin ), tzmin );
    tmax = min ( min ( txmax, tymax ), tzmax );

    return tmax >= tmin ;

  };

  double Tmin(void) const { return tmin; }
  double Tmax(void) const { return tmax; }
  double R(void)    const { return tmax - tmin; } // distance traveled in the crystal
};



void
montecarlo_crist(int n, double exponent) // funzione che prende n raggio cosmici, esponente distribuzione angolare.
{
  auto start = std::chrono::high_resolution_clock::now();

  // TH1F * exponentCheck = new TH1F( "exponentCheck_pippo","Check cosTheta", 100,0,1);

  TFile *fileOut = new TFile("montecarlo_cristalli.root", "RECREATE");
  TTree *tree = new TTree("T", "Hit nei cristalli");

  // detector centrale genera raggi
  // Detector up( 0. , .53 , 0.09 , .36 , 0.08 ); // il detector sopra.
  // CosmicRay ray( exponent , .51, .40); // raggio cosmico passante per scintillatore centrale
  // Cristallo c11(0.09 , 0.47 , 0.1 , 0.205, -0.13, -0.025);
  // Cristallo c12(0.09 , 0.47 , 0.205 , 0.31, -0.13, -0.025);
  // Cristallo c21(0.09 , 0.47 , 0.1 , 0.205, -0.235, -0.13);
  // Cristallo c22(0.09 , 0.47 , 0.205 , 0.31, -0.235, -0.13);
  // Cristallo c31(0.09 , 0.47 , 0.1 , 0.205, -0.34, -0.235);
  // Cristallo c32(0.09 , 0.47 , 0.205 , 0.31, -0.34, -0.235);
  // Detector down( 0. , .51 , 0. , .40 , -.425); // il detector sotto.

  // detector sopra genera raggi
  Detector up( 0, 0.51, -0.09, 0.31, -0.08); // il detector sotto.
  CosmicRay ray( exponent , 0.53, 0.27); // raggio cosmico passante per scintillatore centrale
  Cristallo c11( 0.09 , 0.47 , 0.01 , 0.115 , -0.21 , -0.105 );
  Cristallo c12( 0.09 , 0.47 , 0.115 , 0.22 , -0.21 , -0.105 );
  Cristallo c21( 0.09 , 0.47 , 0.01 , 0.115 , -0.315 , -0.21 );
  Cristallo c22( 0.09 , 0.47 , 0.115 , 0.22 , -0.315 , -0.21 );
  Cristallo c31( 0.09 , 0.47 , 0.01 , 0.115 , -0.42 , -0.315 );
  Cristallo c32( 0.09 , 0.47 , 0.115 , 0.22 , -0.42 , -0.315 );
  Detector down( 0, 0.51, -0.09, 0.31, -0.505); // il detector sotto.

  Cristallo cristalli[6] = { c11, c12, c21, c22, c31, c32 };

  // Array per salvare ingresso, uscita e lunghezza percorsa nei 6 cristalli
  double xin[6], yin[6], zin[6];
  double xout[6], yout[6], zout[6];
  double R[6];

  // Creazione dei rami (Branch) nel TTree
  tree->Branch("xin",  xin,  "xin[6]/D");
  tree->Branch("yin",  yin,  "yin[6]/D");
  tree->Branch("zin",  zin,  "zin[6]/D");
  tree->Branch("xout", xout, "xout[6]/D");
  tree->Branch("yout", yout, "yout[6]/D");
  tree->Branch("zout", zout, "zout[6]/D");
  tree->Branch("R",    R,    "R[6]/D");


  int pairs(0), triples11(0), triples12(0), triples21(0), triples22(0), triples32(0), triples33(0);

  for(int i = 0; i < n ; i++)
  {
      ray.Throw(); // ge  nera raggio cosmico i-esimo
      // exponentCheck -> Fill( ray.CosTheta() ); // riempie istogramma con coseno dei raggi.

    if ( !down.CheckIntersect( ray ) && up.CheckIntersect( ray ) && c11.CheckIntersect( ray ) && c21.CheckIntersect( ray ) ) { // aggiungere '&& up.CheckIntersect( ray )' se si vuole concidenza con up
      pairs++;

      // Conteggi per l'efficienza geometrica che avevi già
      if ( c11.CheckIntersect( ray ) ) triples11++;
      if ( c12.CheckIntersect( ray ) ) triples12++;
      if ( c21.CheckIntersect( ray ) ) triples21++;
      if ( c22.CheckIntersect( ray ) ) triples22++;
      if ( c31.CheckIntersect( ray ) ) triples32++;
      if ( c32.CheckIntersect( ray ) ) triples33++;

      // Ciclo sui 6 cristalli per riempire gli array del TTree
      for (int k = 0; k < 6; k++) 
      {
        // 1. Azzero/inizializzo i valori dell'evento precedente
        R[k] = 0.;
        xin[k]  = yin[k]  = zin[k]  = -999.;
        xout[k] = yout[k] = zout[k] = -999.;

        // 2. Se il raggio colpisce il cristallo k-esimo, calcolo ingresso, uscita e R
        if ( cristalli[k].CheckIntersect( ray ) ) {
          double t_in  = cristalli[k].Tmin();
          double t_out = cristalli[k].Tmax();

          xin[k]  = ray.Xt(t_in);
          yin[k]  = ray.Yt(t_in);
          zin[k]  = ray.Zt(t_in);

          xout[k] = ray.Xt(t_out);
          yout[k] = ray.Yt(t_out);
          zout[k] = ray.Zt(t_out);

          R[k]    = cristalli[k].R();
        }
      }

          // 3. Scrivo l'evento nel TTree
          tree->Fill();

    }

  }
  auto stop = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration<double>(stop - start).count();

  cout << "Tempo generazione Monte Carlo e scrittura: "<< elapsed << " secondi" << endl;


  auto stampaEff = [&](const char* nome, int triples) {
      double eff = triples / double(pairs);
      double err = sqrt(eff * (1.0 - eff) / double(pairs));
      cout << "Efficienza geometrica per " << nome << ": "
          << eff << " +/- " << err << endl;
    };

  cout << "Numero di coincidenze doppie (pairs): " << pairs << endl;
  cout << "11 è cristallo più vicino al muro in alto..." << endl;
  stampaEff("c11", triples11);
  stampaEff("c12", triples12);
  stampaEff("c21", triples21);
  stampaEff("c22", triples22);
  stampaEff("c31", triples32);
  stampaEff("c32", triples33);

  // TF1 f("f","[0] * pow(x,[1])",0,1); 
  // exponentCheck->Fit("f");
  // gStyle->SetOptFit(11111);

  // exponentCheck->Draw();


  fileOut->cd();
  tree->Write();
  fileOut->Close();
  
}












