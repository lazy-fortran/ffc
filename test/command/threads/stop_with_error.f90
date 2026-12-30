program stop_with_error
  implicit none
  character(len=5) :: word = 'third'
  !$omp error at(compilation) severity(warning) message('first')
  !$omp error at(execution) severity(warning)
  !$omp error at(execution) severity(warning) message('second')
  !$omp error at(execution) severity(fatal) message(word//' one')
  stop 7
end program stop_with_error
