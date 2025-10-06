/**
 * Ella Yee
 * 2/1/22
 * 
 * This file contains the ABCDNet class with the implementation of back propagation. Objects of this class are A-B-C-D networks,
 * which have any number of input nodes, two hidden layers with any number of nodes, and any number of output nodes. Calling the
 * main method will instantiate and configure a network, which will run or train based on the value of the runMode variable. In the
 * run mode, weights will either be generated randomly or loaded from an input file, the network will run, and the truth table,
 * which contains results from running the network, will be output to a file. In the train mode, weights will be generated randomly
 * or loaded from an input file, and then they will be adjusted to minimize error according to a gradient descent algorithm with
 * back propagation. The model will run following each adjustment, and in addition to results from running, the lambda value, error
 * threshold, minimum and maximum initial value for weights, reason for exiting training, and final weight values will also be
 * output to a file after the last run. Based on a user determined frequency, weights will be periodically updated in an output
 * file throughout the training process.
 * 
 * Table of Contents:
 * public static void main(String[] args) throws FileNotFoundException, IOException
 * public ABCDNet(String controlFileName) throws FileNotFoundException, IOException
 * public void configureNetwork() throws FileNotFoundException
 * public void runNet() throws FileNotFoundException, IOException
 * public void allocateArrays()
 * public void loadValues() throws FileNotFoundException, IOException
 * public void loadFileWeights() throws FileNotFoundException, IOException
 * public void generateRandomWeights(double min, double max) throws FileNotFoundException
 * public void populateTruthTable() throws FileNotFoundException
 * public void echoConfig() throws IOException
 * public void echoWeights() throws IOException
 * public void runModeRun(int inputSet)
 * public void reportSetResults(int inputSet) throws IOException
 * public void trainNet() throws FileNotFoundException, IOException
 * public double train() throws IOException
 * public void trainModeRun(int inputSet)
 * public void adjustWeights(int inputSet)
 * public void reportTrainingResults(double maxError) throws IOException
 * public void reportError(double maxError) throws IOException
 * public double activationFunction(double theta)
 * public double activationDerivative(double theta)
 */

import java.io.File;
import java.util.Scanner;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.io.FileWriter;
import java.io.IOException;

public class ABCDNet
{
   // run and train variables
   private static boolean runMode;
   private boolean loadWeights;
   private int Nm;
   private int Nk;
   private int Nj;
   private int Ni;
   private int numTrainingSets;
   private double [] thetaKArray;
   private double [] thetaJArray;
   private double [] thetaIArray;
   private double [] aK;
   private double [] aJ;
   private double [] psiJArray;
   private double [] psiIArray;
   private double [][] truthTable;
   private double [][] weightsMK;
   private double [][] weightsKJ;
   private double [][] weightsJI;
   private double randomMin;
   private double randomMax;
   private double errorThreshold;
   private double lambda;
   private int maxIterations;
   private int weightUpdateFrequency;
   private int iterations;
   private double error;
   private long trainingTime;

   // file input and output variables
   private static String defaultControlFile;
   private String runFileName;
   private String trainFileName;
   private String truthTableFileName;
   private String weightInputFileName;
   private String weightOutputFileName;
   private String outputFileName;
   private FileWriter outputWriter;
   private FileWriter weightWriter;

/**
 * Main method for class ABCDNet. Sets the configuration file for this network to a default file (defaultControlFile.txt) or a user
 * specified file, depending on whether an alternate file name is passed through the command line. Instantiates an ABCDNet object 
 * and then calls runNet() or trainNet() depending on the network's configured mode.
 *
 * @param args   arguments from the command line
 */
   public static void main(String[] args) throws FileNotFoundException, IOException
   {
      defaultControlFile = "defaultControlFile.txt";
      String controlFileName;

      if (args.length > 0) controlFileName = args[0];
      else controlFileName = defaultControlFile;
     
      ABCDNet network = new ABCDNet(controlFileName);

      if (runMode) network.runNet();
      else network.trainNet();
   } // public static void main(String[] args) throws FileNotFoundException, IOException

/**
 * Constructor for objects of the class ABCDNet. Initializes the runFileName, trainFileName, truthTableFileName, 
 * weightInputFileName, weightOutputFileName, and outputFileName variables to appropriate strings. Instantiates a FileWriter
 * object corresponding to outputFileName. Finally, calls the configureNetwork() method.
 * 
 * @param controlFileName   the name of the configuration file for this network (a String object)
 */
   public ABCDNet(String controlFileName) throws FileNotFoundException, IOException
   {
      File controlFile = new File(controlFileName);
      Scanner scanner = new Scanner(new FileInputStream(controlFile));

      runFileName = scanner.next();
      trainFileName = scanner.next();
      truthTableFileName = scanner.next();
      weightInputFileName = scanner.next();
      weightOutputFileName = scanner.next();
      outputFileName = scanner.next();
      outputWriter = new FileWriter(outputFileName);

      configureNetwork();
   } // public ABCDNet(String controlFileName) throws FileNotFoundException, IOException

/**
 * Configures the network by initializing the runMode variable (true for running and false for training), the loadWeights variable
 * (true for loading from file and false for random generation), the number of nodes in each of the network's four layers, and the
 * number of training sets. If in training mode, initializes the maximum iterations, minimum and maximum starting weight values,
 * error threshold, lambda value, weight update frequency, number of iterations, and error. The value of weightUpdateFrequency
 * determines how many iterations pass between each time the weights in the weight output file are updated. Labels at the top of
 * each file that lists variables contained within the file will be ignored.
 */
   public void configureNetwork() throws FileNotFoundException
   {
      File runFile = new File(runFileName);
      Scanner runScanner = new Scanner(new FileInputStream(runFile));
      runScanner.skip("Contains: runMode, loadWeights, Nm, Nk, Nj, Ni, numTrainingSets\n\n");

      runMode = runScanner.nextBoolean();
      loadWeights = runScanner.nextBoolean();
      Nm = runScanner.nextInt();
      Nk = runScanner.nextInt();
      Nj = runScanner.nextInt();
      Ni = runScanner.nextInt();
      numTrainingSets = runScanner.nextInt();

      if (!runMode)
      {
         File trainFile = new File(trainFileName);
         Scanner trainScanner = new Scanner(new FileInputStream(trainFile));
         trainScanner.skip("Contains: maxIterations, randomMin, randomMax, errorThreshold, lambda, weightUpdateFrequency\n\n");

         maxIterations = trainScanner.nextInt();
         randomMin = trainScanner.nextDouble();
         randomMax = trainScanner.nextDouble();
         errorThreshold = trainScanner.nextDouble();
         lambda = trainScanner.nextDouble();
         weightUpdateFrequency = trainScanner.nextInt();
         iterations = 1;
         error = 0.0;
      } // if (!runMode)
   } // public void configureNetwork() throws FileNotFoundException

/**
 * Executes the network in run mode. Allocates space for necessary arrays, loads appropriate values into the arrays, echoes the
 * network configuration to the user in the output file, and then runs the network for each set of input activations. Writes the
 * weights to a file after running is finished.
 */
   public void runNet() throws FileNotFoundException, IOException
   {
      allocateArrays();
      loadValues();
      echoConfig();

      for (int x = 1; x <= numTrainingSets; x++)
      {
         runModeRun(x);
         reportSetResults(x);
      }

      echoWeights();
      outputWriter.close();
   } // public void runNet() throws FileNotFoundException, IOException

/**
 * Allocates 1D arrays for theta values in the output layer and activation values in hidden layers. Allocates 2D arrays for weights
 * between layers and the truth table. If in train mode, 1D arrays will also be initialized for theta values in the hidden layers
 * and psi values corresponding to the two rightmost layers (second hidden layer and output layer).
 */
   public void allocateArrays()
   {
      thetaIArray = new double[Ni + 1];
      aK = new double[Nk + 1];
      aJ = new double[Nj + 1];
      weightsMK = new double[Nm + 1][Nk + 1];
      weightsKJ = new double[Nk + 1][Nj + 1];
      weightsJI = new double[Nj + 1][Ni + 1];
      truthTable = new double[numTrainingSets + 1][Nm + Ni + 1];

      if (!runMode)
      {
         thetaKArray = new double[Nk + 1];
         thetaJArray = new double[Nj + 1];
         psiJArray = new double[Nj + 1];
         psiIArray = new double[Ni + 1];
      }
   } // public void allocateArrays()

/**
 * Populates the weight arrays by either loading values from an input file or generating random values, depending on the value of
 * the loadWeights instance variable. If weights are randomly generated, the range of possible values will default to [-1.0, 1.0] 
 * in run mode and will be specified by the variables randomMin and randomMax in train mode. Then populates the truth table.
 */
   public void loadValues() throws FileNotFoundException, IOException
   { 
      if (loadWeights) loadFileWeights();

      else
      {
         if (runMode) generateRandomWeights(-1.0, 1.0);      // weight range defaults to [-1.0, 1.0] to just run
         else generateRandomWeights(randomMin, randomMax);       // weight range determined by randomMin and randomMax to train
      }

      populateTruthTable();
   } // public void loadValues() throws FileNotFoundException, IOException

/**
 * Assigns values in the weightsMK, weightsKJ, and weightsJI arrays to doubles found in an input file. Leaves a warning in the
 * output file if the weights in the input file will not accommodate the number of input, hidden, and output nodes in the network.
 */
   public void loadFileWeights() throws FileNotFoundException, IOException
   {
      File weightFile = new File(weightInputFileName);
      Scanner weightScanner = new Scanner(new FileInputStream(weightFile));
      int fileNm = weightScanner.nextInt();
      int fileNk = weightScanner.nextInt();
      int fileNj = weightScanner.nextInt();
      int fileNi = weightScanner.nextInt();

      if (fileNm != Nm || fileNk != Nk || fileNj != Nj || fileNi != Ni)
         outputWriter.write("This weight input file will not accommodate the number of nodes in this network.");

      // load mk weights
      weightScanner.skip("\nmk weights:");
      for (int m = 1; m <= Nm; m++)
      {
         for (int k = 1; k <= Nk; k++)
         {
            weightsMK[m][k] = weightScanner.nextDouble();
         }
      }

      // load kj weights
      weightScanner.skip(" \nkj weights:");
      for (int k = 1; k <= Nk; k++)
      {
         for (int j = 1; j <= Nj; j++)
         {
            weightsKJ[k][j] = weightScanner.nextDouble();
         }
      }

      // load ji weights
      weightScanner.skip(" \nji weights:");
      for (int j = 1; j <= Nj; j++)
      {
         for (int i = 1; i <= Ni; i++)
         {
            weightsJI[j][i] = weightScanner.nextDouble();
         }
      }
   } // public void loadFileWeights() throws FileNotFoundException, IOException

/**
 * Populates the weightsMK, weightsKJ, and weightsJI arrays by generating random numbers within a range specified through 
 * parameters.
 * 
 * @param min   the least allowed weight value
 * @param max   the greatest allowed weight value
 */
   public void generateRandomWeights(double min, double max) throws FileNotFoundException
   {
      // generate mk weights
      for (int m = 1; m <= Nm; m++)
      {
         for (int k = 1; k <= Nk; k++)
         {
            weightsMK[m][k] = min + Math.random() * (max - min);
         }
      }

      // generate kj weights
      for (int k = 1; k <= Nk; k++)
      {
         for (int j = 1; j <= Nj; j++)
         {
            weightsKJ[k][j] = min + Math.random() * (max - min);
         }
      }

      // generate ji weights
      for (int j = 1; j <= Nj; j++)
      {
         for (int i = 1; i <= Ni; i++)
         {
            weightsJI[j][i] = min + Math.random() * (max - min);
         }
      }
   } // public void generateRandomWeights(double min, double max) throws FileNotFoundException

/**
 * Loads the input activations and target outputs into the truth table from a file.
 */
   public void populateTruthTable() throws FileNotFoundException
   {
      File truthTableFile = new File(truthTableFileName);
      Scanner truthTableScanner = new Scanner(new FileInputStream(truthTableFile));
      int truthTableColumns = Nm + Ni;

      for (int x = 1; x <= numTrainingSets; x++)
      {
         for (int y = 1; y <= truthTableColumns; y++)
         {
            truthTable[x][y] = truthTableScanner.nextDouble();
         }
      }
   } // public void populateTruthTable() throws FileNotFoundException

/**
 * Writes the configuration information for the network, including the number of input, hidden, and output nodes, to the output
 * file. If in train mode, the maximum iterations, minimum and maximum starting weights, error threshold, lambda value, and
 * iterations between weight updates are also output.
 */
   public void echoConfig() throws IOException
   {
      outputWriter.write("NETWORK CONFIGURATION\n");
      outputWriter.write("Input layer nodes: " + Nm + "\n");
      outputWriter.write("First hidden layer nodes: " + Nk + "\n");
      outputWriter.write("Second hidden layer nodes: " + Nj + "\n");
      outputWriter.write("Output layer nodes: " + Ni + "\n");

      if (!runMode)
      {
         outputWriter.write("Max iterations: " + maxIterations + "\n");
         outputWriter.write("Minimum starting weight: " + randomMin + "\n");
         outputWriter.write("Maximum starting weight: " + randomMax + "\n");
         outputWriter.write("Error threshold: " + errorThreshold + "\n");
         outputWriter.write("Lambda value: " + lambda + "\n");
         outputWriter.write("Iterations between weight updates: " + weightUpdateFrequency + "\n\n");
         outputWriter.write("ITERATION 1\n");
      } // if (!runMode)
   } // public void echoConfig() throws IOException
 
/**
 * Writes the number of input, hidden, and output nodes in the network to weightOutputFile. If the weights output by this method
 * are later used with a different network, these numbers can be used to determine whether the weights will accommodate the number
 * of nodes in that network. Then outputs values held in the weightsMK, weightsKJ, and weightsJI arrays to the appropriate file. 
 * mk weights are listed in the order {{w000, w001...w00k}...{w0m0, w0m1...w0mk}}. kj weights are listed 
 * {{w100, w101...w10j}...{w1k0, w1k1...w1kj}}. ji weights are listed {{w200, w201...w20i}...{w2j0, w2j1...w2ji}}.
 */
   public void echoWeights() throws IOException
   {
      weightWriter = new FileWriter(weightOutputFileName);
      weightWriter.write(String.valueOf(Nm) + "\n");
      weightWriter.write(String.valueOf(Nk) + "\n");
      weightWriter.write(String.valueOf(Nj) + "\n");
      weightWriter.write(String.valueOf(Ni) + "\n");

      // output mk weights
      weightWriter.write("mk weights: \n");
      for (int m = 1; m <= Nm; m++)
      {
         for (int k = 1; k <= Nk; k++)
         {
            weightWriter.write(weightsMK[m][k] + " ");
         }

         weightWriter.write("\n");
      }

      // output kj weights
      weightWriter.write("kj weights: \n");
      for (int k = 1; k <= Nk; k++)
      {
         for (int j = 1; j <= Nj; j++)
         {
            weightWriter.write(weightsKJ[k][j] + " ");
         }

         weightWriter.write("\n");
      }
       
      // output ji weights
      weightWriter.write("ji weights: \n");
      for (int j = 1; j <= Nj; j++)
      {
         for (int i = 1; i <= Ni; i++)
         {
            weightWriter.write(weightsJI[j][i] + " ");
         }

         weightWriter.write("\n");
      }

      weightWriter.close();
   } // public void echoWeights() throws IOException

/**
 * Runs the network for a given inputSet in run mode. Populates aK by summing the products of input activations and
 * appropriate weights, then applying the activation function to this sum. Populates aJ by summing the products of aK values and
 * appropriate weights, then applying the activation function to this sum. Then populates thetaIArray by summing the products of
 * values from the aJ and the appropriate weights. ThetaI values are saved in an array so that running the network and 
 * outputting results from running the network can be executed in separate methods.
 *
 * @param inputSet   the row index of the intended input activations in the truth table
 */
   public void runModeRun(int inputSet)
   {
      double thetaK;
      double thetaJ;
      double thetaI; 
      
      // populate aK
      for (int k = 1; k <= Nk; k++)
      {
         thetaK = 0.0;

         for (int m = 1; m <= Nm; m++)
         {
            thetaK += weightsMK[m][k] * truthTable[inputSet][m];
         }

         aK[k] = activationFunction(thetaK);
      } // for (int k = 1; k <= Nk; k++)

      // populate aJ
      for (int j = 1; j <= Nj; j++)
      {
         thetaJ = 0.0;

         for (int k = 1; k <= Nk; k++)
         {
            thetaJ += weightsKJ[k][j] * aK[k];
         }

         aJ[j] = activationFunction(thetaJ);
      } // for (int j = 1; j <= Nj; j++)

      // populate thetaIArray
      for (int i = 1; i <= Ni; i++)
      {
         thetaI = 0.0;

         for (int j = 1; j <= Nj; j++)
         {
            thetaI += weightsJI[j][i] * aJ[j];
         }

         thetaIArray[i] = thetaI;
      } // for (int i = 1; i <= Ni; i++)
   } // public void runModeRun(int inputSet)

/**
 * Writes a report of the results from running the network on a given input set to the output file. The report includes the input
 * values, the target output value, and the f0 achieved.
 * 
 * @param inputSet   the row index of the intended input activations in the truth table
 */
   public void reportSetResults(int inputSet) throws IOException
   {
      // write input to file
      outputWriter.write("Input: (");
      for (int m = 1; m < Nm; m++)
      {
         outputWriter.write(truthTable[inputSet][m] + ", ");
      }
      outputWriter.write(truthTable[inputSet][Nm] + ")   ");
       
      // write target output to file
      outputWriter.write("T: (");
      for (int i = 1; i < Ni; i++)
      {
         outputWriter.write(truthTable[inputSet][Nm + i] + ", ");
      }
      outputWriter.write(truthTable[inputSet][Nm + Ni] + ")   ");

      // write actual output to file
      outputWriter.write("F: (");
      for (int i = 1; i < Ni; i++)
      {
         outputWriter.write(activationFunction(thetaIArray[i]) + ", ");
      }
      outputWriter.write(activationFunction(thetaIArray[Ni]) + ")\n");
   } // public void reportSetResults(int inputSet) throws IOException

/**
 * Executes the network in train mode. Allocates arrays for storing weights, theta values in the hidden and output layers,
 * activation values in the hidden layers, and the truth table. Loads appropriate values into the arrays, echoes the network
 * configuration to the user, trains the network based on the configuration, and then reports results to the user. Periodically
 * updates weightUpdateFile, depending on the value of the weightUpdateFrequency variable. Regardless of the value of the variable,
 * the final set of weights will be output once training is finished. 
 */
   public void trainNet() throws FileNotFoundException, IOException
   {
      allocateArrays();
      loadValues();
      echoConfig();
      double maxError = train();
      reportTrainingResults(maxError);
      echoWeights();
      outputWriter.close();
   } // public void trainNet() throws FileNotFoundException, IOException

/**
 * Repeatedly runs the network then adjusts the values of weights according to a gradient descent algorithm with back propagation
 * until the error is below a predetermined error threshold or the maximum number of allowed iterations has been reached. The error
 * for one iteration is the highest error across all input sets. Periodically updates weightUpdateFile based on the value of the
 * weightUpdateFrequency variable. The time taken to train the network will be saved in milliseconds.
 * 
 * @return   a double representing the error at training termination
 */
   public double train() throws IOException
   {
      long start = System.currentTimeMillis();
      double maxError = errorThreshold + 1.0;
       
      while (iterations <= maxIterations && maxError >= errorThreshold)
      {
         maxError = 0.0;

         for (int x = 1; x <= numTrainingSets; x++)
         {
            trainModeRun(x);
            if (iterations == 1) reportSetResults(x);
            if (error > maxError) maxError = error;
            adjustWeights(x);
         }

         if (iterations == 1) reportError(maxError);                  // report error from training if this is the first iteration
         if (iterations % weightUpdateFrequency == 0) echoWeights();  // update weightOutputFile based on user specified frequency
         iterations++;
      } // while (iterations <= maxIterations && maxError >= errorThreshold)

      long end = System.currentTimeMillis();
      trainingTime = end - start;
      return maxError;
   } // public double train() throws IOException

/**
 * Runs the network for a given inputSet in train mode. First populates thetaKArray by summing the products of input activations
 * and the appropriate weights. Populates aK by applying the activation function to values in the thetaKArray. Repeats this process
 * with aK values instead of input activations to populate thetaJArray and aJ. Then populates thetaIArray and psiArray (to be used
 * for weight adjustment as part of back propagation), and increments the total error by 0.5 times the square of the difference
 * between the target and actual output. ThetaI values are saved in an array so that running the network and outputting results
 * from running the network can be executed in separate methods.
 *
 * @param inputSet   the row index of the intended input activations in the truth table
 */
   public void trainModeRun(int inputSet)
   {
      error = 0.0;
      double thetaK;
      double thetaJ;
      double thetaI;
      double omegaI;

      // populate thetaKArray, aK
      for (int k = 1; k <= Nk; k++)
      {
         thetaK = 0.0;

         for (int m = 1; m <= Nm; m++)
         {
            thetaK += weightsMK[m][k] * truthTable[inputSet][m];
         }

         thetaKArray[k] = thetaK;
         aK[k] = activationFunction(thetaK);
      } // for (int k = 1; k <= Nk; k++)

      // populate thetaJArray, aJ
      for (int j = 1; j <= Nj; j++)
      {
         thetaJ = 0.0;

         for (int k = 1; k <= Nk; k++)
         {
            thetaJ += weightsKJ[k][j] * aK[k];
         }

         thetaJArray[j] = thetaJ;
         aJ[j] = activationFunction(thetaJ);
      } // for (int j = 1; j <= Nj; j++)

      // populate thetaIArray, psiIArray
      for (int i = 1; i <= Ni; i++)
      {
         thetaI = 0.0;

         for (int j = 1; j <= Nj; j++)
         {
            thetaI += weightsJI[j][i] * aJ[j];
         }

         thetaIArray[i] = thetaI;
         omegaI = truthTable[inputSet][Nm + i] - activationFunction(thetaIArray[i]);
         psiIArray[i] = activationDerivative(thetaI) * omegaI;
         error += 0.5 * omegaI * omegaI;
      } // for (int i = 1; i <= Ni; i++)
   } // public void trainModeRun(int inputSet)

/**
 * Adjusts the weights based on results from running the network on a specified input set by utilizing psiI, thetaK, thetaJ, aK,
 * and aJ values that were stored during evaluation. Follows a back propagation algorithm so that each weight is updated as soon as
 * it is no longer needed for calculations.
 * 
 * @param inputSet   the row index of the intended input activations in the truth table
 */
   public void adjustWeights(int inputSet)
   {
      double omegaJ;
      double omegaK;
      double psiK;

      // adjust ji weights
      for (int j = 1; j <= Nj; j++)
      {
         omegaJ = 0.0;

         for (int i = 1; i <= Ni; i++)
         {
            omegaJ += psiIArray[i] * weightsJI[j][i];
            weightsJI[j][i] += lambda * aJ[j] * psiIArray[i];
         }

         psiJArray[j] = omegaJ * activationDerivative(thetaJArray[j]);
      } // for (int j = 1; j <= Nj; j++)

      // adjust kj and mk weights
      for (int k = 1; k <= Nk; k++)
      {
         omegaK = 0.0;

         for (int j = 1; j <= Nj; j++)
         {
            omegaK += psiJArray[j] * weightsKJ[k][j];
            weightsKJ[k][j] += lambda * aK[k] * psiJArray[j];
         }

         psiK = omegaK * activationDerivative(thetaKArray[k]);

         for (int m = 1; m <= Nm; m++)
         {
            weightsMK[m][k] += lambda * truthTable[inputSet][m] * psiK;
         }
      } // for (int k = 1; k <= Nk; k++)
   } // public void adjustWeights(int inputSet)

/**
 * Writes a report on the model's training performance to the output file. Writes the number of iterations, the truth table for the
 * final iteration, and the reason for termination. Also provides the training duration in milliseconds.
 * 
 * @param maxError   the highest error across all input sets during the last run before termination
 */
   public void reportTrainingResults(double maxError) throws IOException
   {
      iterations--;
      outputWriter.write("ITERATION " + iterations + "\n");

      for (int x = 1; x <= numTrainingSets; x++)
      {
         trainModeRun(x);
         reportSetResults(x);
      }

      reportError(maxError);
      
      if (iterations >= maxIterations) 
         outputWriter.write("Termination: Number of iterations has reached maximum allowed (" + maxIterations + ").\n");
         
      if (maxError < errorThreshold) 
         outputWriter.write("Termination: Error is below threshold.\n");

      outputWriter.write("Training Duration: " + String.valueOf(trainingTime) + " ms");
   } // public void reportTrainingResults(double maxError) throws IOException

/**
 * Reports the error after running the network. Writes the error threshold as well so that the two values can be compared.
 * 
 * @param maxError   the highest error across all input sets after running the network
 */
   public void reportError(double maxError) throws IOException
   {
      outputWriter.write("Error: " + maxError + "   Threshold: " + errorThreshold + "\n\n");
   }

/**
 * Calculates the activation function (the sigmoid function in this case) of a specified value.
 * 
 * @param theta   the input to the function
 * @return        the sigmoid of the specified input
 */
   public double activationFunction(double theta)
   {
      return 1.0 / (1.0 + Math.exp(-theta));
   }

/**
 * Calculates the derivative of the activation function (sigmoid function in this case) for a specified value.
 * 
 * @param theta   the input to the function
 * @return        the derivative of the sigmoid at the specified input
 */
   public double activationDerivative(double theta)
   {
      double activation = activationFunction(theta);
      return activation * (1.0 - activation);
   }
} // public class ABCDNet